"""Bounded XMLDSig verification. Embedded keys never establish signer trust."""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import re

DS = "http://www.w3.org/2000/09/xmldsig#"
C14N = "http://www.w3.org/TR/2001/REC-xml-c14n-20010315"
EXCLUSIVE_C14N = "http://www.w3.org/2001/10/xml-exc-c14n#"
RSA_SHA256 = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256"
SHA256_URI = "http://www.w3.org/2001/04/xmlenc#sha256"
ENVELOPED = f"{DS}enveloped-signature"


class UnsupportedSignature(ValueError):
    pass


def _decode(value: str | None) -> bytes:
    if not value:
        raise ValueError("Missing base64 signature data")
    value = "".join(value.split())
    if len(value) > 131072:
        raise UnsupportedSignature("Signature field exceeds the supported size")
    return base64.b64decode(value, validate=True)


def _one(parent, name):
    nodes = parent.findall(f"{{{DS}}}{name}")
    if len(nodes) != 1:
        raise ValueError(f"Expected exactly one {name}")
    return nodes[0]


def _algorithm(parent, name):
    node = _one(parent, name)
    if len(node):
        raise UnsupportedSignature(f"Unsupported {name} parameters")
    return node.get("Algorithm")


def _canonicalize(node, algorithm, etree):
    if algorithm not in {C14N, EXCLUSIVE_C14N}:
        raise UnsupportedSignature("Unsupported canonicalization algorithm")
    _check_context(node)
    # Detach the subtree while retaining its namespace map before inclusive C14N.
    return etree.tostring(copy.deepcopy(node), method="c14n", exclusive=algorithm == EXCLUSIVE_C14N, with_comments=False)


def _check_context(node):
    if any(name.startswith("{http://www.w3.org/XML/1998/namespace}")
           for ancestor in node.iterancestors() for name in ancestor.attrib):
        raise UnsupportedSignature("Canonicalization of inherited xml:* attributes is unsupported")


def _reference_bytes(target, signature, transforms, etree):
    _check_context(target)
    algorithms = []
    if transforms is not None:
        for transform in transforms:
            if transform.tag != f"{{{DS}}}Transform" or len(transform):
                raise UnsupportedSignature("Unsupported Reference transform parameters")
            algorithms.append(transform.get("Algorithm"))
    # ponytail: enveloped + C14N 1.0/exclusive only; reject XPath/XSLT and other transforms.
    if algorithms and algorithms[0] == ENVELOPED:
        algorithms.pop(0)
        nodes = list(target.iter())
        if signature in nodes:
            index = nodes.index(signature)
            target = copy.deepcopy(target)
            removed = list(target.iter())[index]
            parent, previous = removed.getparent(), removed.getprevious()
            if parent is None:
                raise ValueError("Signature cannot be the signed invoice")
            if removed.tail:
                if previous is None:
                    parent.text = (parent.text or "") + removed.tail
                else:
                    previous.tail = (previous.tail or "") + removed.tail
            parent.remove(removed)
    if len(algorithms) > 1:
        raise UnsupportedSignature("Unsupported Reference transform sequence")
    return _canonicalize(target, algorithms[0] if algorithms else C14N, etree)


def _public_key(signature, RSA):
    info = _one(signature, "KeyInfo")
    certificates = info.findall(f".//{{{DS}}}X509Certificate")
    values = info.findall(f"{{{DS}}}KeyValue/{{{DS}}}RSAKeyValue")
    if len(certificates) == 1 and not values:
        from Crypto.Util.asn1 import DerSequence
        certificate = _decode(certificates[0].text)
        if len(DerSequence().decode(certificate)) != 3:
            raise ValueError("X509Certificate is not a certificate")
        key = RSA.import_key(certificate)
        source = "EMBEDDED_CERTIFICATE"
    elif len(values) == 1 and not certificates:
        value = values[0]
        modulus = int.from_bytes(_decode(_one(value, "Modulus").text), "big")
        exponent = int.from_bytes(_decode(_one(value, "Exponent").text), "big")
        if not 2048 <= modulus.bit_length() <= 8192 or not 3 <= exponent <= 0xffffffff:
            raise UnsupportedSignature("Unsupported RSA key size or exponent")
        key = RSA.construct((modulus, exponent))
        source = "EMBEDDED_RSA_KEY"
    else:
        raise UnsupportedSignature("Expected one embedded certificate or RSA public key")
    if not 2048 <= key.size_in_bits() <= 8192:
        raise UnsupportedSignature("RSA key must contain 2048 to 8192 bits")
    return key, source


def verify_xml_signatures(original: bytes, *, normalized: bool = False) -> dict:
    """Verify every digest/signature against original bytes; never validate a CA chain."""
    result = {"status": "NOT_VERIFIED", "trust_chain_status": "NOT_VALIDATED", "signatures": []}
    if normalized:
        result["reason"] = "XML was normalized; verification requires the original well-formed document"
        return result
    try:
        from lxml import etree
        from Crypto.Hash import SHA256
        from Crypto.PublicKey import RSA
        from Crypto.Signature import pkcs1_15
    except ImportError:
        result.update(status="UNAVAILABLE", reason="lxml and pycryptodome are required")
        return result
    try:
        if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", original.replace(b"\x00", b""), re.IGNORECASE):
            raise ValueError("DOCTYPE/ENTITY forbidden")
        root = etree.fromstring(original, etree.XMLParser(resolve_entities=False, load_dtd=False,
                                 no_network=True, huge_tree=False, remove_blank_text=False))
        if root.getprevious() is not None or root.getnext() is not None:
            raise UnsupportedSignature("Document-level comments/processing instructions are unsupported")
        ids = {}
        payload = None
        payload_count = 0
        signatures = []
        for node in root.iter():
            if not isinstance(node.tag, str):
                continue
            local = etree.QName(node).localname
            if local == "DLHDon":
                payload_count += 1
                payload = node
            if local == "Signature":
                if node.tag != f"{{{DS}}}Signature":
                    raise ValueError("Signature lacks XMLDSig namespace")
                signatures.append(node)
            for name, value in node.attrib.items():
                if etree.QName(name).localname.lower() == "id":
                    if not value or value in ids:
                        raise ValueError("Duplicate or empty XML ID")
                    ids[value] = node
        if payload_count > 1:
            raise ValueError("Ambiguous invoice payload")
        payload = payload if payload is not None else root
        if not signatures:
            result["status"] = "NOT_PRESENT"
            return result
        if len(signatures) > 8:
            raise UnsupportedSignature("Too many XML signatures")
        for signature in signatures:
            detail = {"signature_id": signature.get("Id"), "status": "INVALID", "payload_covered": False,
                      "signed_payload": etree.QName(payload).localname}
            result["signatures"].append(detail)
            try:
                signed_info = _one(signature, "SignedInfo")
                if _algorithm(signed_info, "SignatureMethod") != RSA_SHA256:
                    raise UnsupportedSignature("Only RSA-SHA256 is supported")
                canonical_method = _algorithm(signed_info, "CanonicalizationMethod")
                references = signed_info.findall(f"{{{DS}}}Reference")
                if not references:
                    raise ValueError("Signature has no Reference")
                if len(references) > 8:
                    raise UnsupportedSignature("More than 8 signature references")
                for reference in references:
                    uri = reference.get("URI")
                    if uri == "":
                        target = root
                    elif uri and uri.startswith("#") and uri[1:] in ids:
                        target = ids[uri[1:]]
                    else:
                        raise UnsupportedSignature("Only local existing Reference URIs are supported")
                    if _algorithm(reference, "DigestMethod") != SHA256_URI:
                        raise UnsupportedSignature("Only SHA256 digests are supported")
                    transforms = reference.findall(f"{{{DS}}}Transforms")
                    if len(transforms) > 1:
                        raise ValueError("Duplicate Reference Transforms")
                    canonical = _reference_bytes(target, signature, transforms[0] if transforms else None, etree)
                    expected = _decode(_one(reference, "DigestValue").text)
                    if not hmac.compare_digest(hashlib.sha256(canonical).digest(), expected):
                        raise ValueError("Reference digest mismatch")
                    if target is payload or target in payload.iterancestors():
                        detail["payload_covered"] = True
                if not detail["payload_covered"]:
                    raise ValueError("Signature does not cover the parsed invoice payload")
                key, source = _public_key(signature, RSA)
                pkcs1_15.new(key).verify(SHA256.new(_canonicalize(signed_info, canonical_method, etree)),
                                         _decode(_one(signature, "SignatureValue").text))
                detail.update(status="VALID_UNTRUSTED", key_source=source)
            except UnsupportedSignature as exc:
                detail.update(status="UNSUPPORTED", reason=str(exc))
            except (ValueError, TypeError, etree.LxmlError) as exc:
                detail.update(status="INVALID", reason=str(exc))
        statuses = {item["status"] for item in result["signatures"]}
        result["status"] = "INVALID" if "INVALID" in statuses else "UNSUPPORTED" if "UNSUPPORTED" in statuses else "VALID_UNTRUSTED"
    except UnsupportedSignature as exc:
        result.update(status="UNSUPPORTED", reason=str(exc))
    except (ValueError, TypeError, etree.LxmlError) as exc:
        result.update(status="INVALID", reason=str(exc))
    return result
