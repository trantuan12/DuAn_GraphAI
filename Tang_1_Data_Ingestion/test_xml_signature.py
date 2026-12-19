"""Real RSA signatures, digest tampering, wrapping and fail-closed XMLDSig cases."""

import base64
import copy
import hashlib
import unittest
from pathlib import Path

from Crypto.Hash import SHA256
from Crypto.PublicKey import RSA
from Crypto.Signature import pkcs1_15
from lxml import etree

from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml
from Tang_1_Data_Ingestion.xml_signature import C14N, DS, ENVELOPED, EXCLUSIVE_C14N, RSA_SHA256, SHA256_URI


class TestXMLSignature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = RSA.generate(2048)

    def signed_xml(self, *, canonical_method=C14N, whole_document=False, unrelated=False):
        root = etree.fromstring(b'<HDon><DLHDon Id="invoice"><TTChung><KHHDon>C26ABC</KHHDon>'
                                b'<SHDon>1</SHDon><NLap>2026-01-10</NLap></TTChung>'
                                b'<NDHDon><NBan><Ten>A &amp; B</Ten><MST>0100000001</MST></NBan>'
                                b'<NMua><Ten>Buyer</Ten></NMua></NDHDon></DLHDon><DSCKS><NBan/></DSCKS></HDon>')
        signature = etree.SubElement(root.find('DSCKS/NBan'), f'{{{DS}}}Signature', nsmap={'ds': DS})
        info = etree.SubElement(signature, f'{{{DS}}}SignedInfo')
        etree.SubElement(info, f'{{{DS}}}CanonicalizationMethod', Algorithm=canonical_method)
        etree.SubElement(info, f'{{{DS}}}SignatureMethod', Algorithm=RSA_SHA256)
        target = root if whole_document else root.find('DLHDon')
        if unrelated:
            target = etree.SubElement(signature, f'{{{DS}}}Object', Id='unrelated')
            target.text = 'Only this text is signed'
        reference = etree.SubElement(info, f'{{{DS}}}Reference', URI='' if whole_document else '#unrelated' if unrelated else '#invoice')
        transforms = etree.SubElement(reference, f'{{{DS}}}Transforms')
        if whole_document:
            etree.SubElement(transforms, f'{{{DS}}}Transform', Algorithm=ENVELOPED)
        etree.SubElement(transforms, f'{{{DS}}}Transform', Algorithm=canonical_method)
        etree.SubElement(reference, f'{{{DS}}}DigestMethod', Algorithm=SHA256_URI)
        digest = etree.SubElement(reference, f'{{{DS}}}DigestValue')
        signature_value = etree.SubElement(signature, f'{{{DS}}}SignatureValue')
        key_info = etree.SubElement(signature, f'{{{DS}}}KeyInfo')
        key_value = etree.SubElement(etree.SubElement(key_info, f'{{{DS}}}KeyValue'), f'{{{DS}}}RSAKeyValue')
        for name, number in [('Modulus', self.key.n), ('Exponent', self.key.e)]:
            etree.SubElement(key_value, f'{{{DS}}}{name}').text = base64.b64encode(number.to_bytes((number.bit_length() + 7) // 8, 'big')).decode()
        if whole_document:
            target = copy.deepcopy(root)
            removed = target.find(f'.//{{{DS}}}Signature')
            removed.getparent().remove(removed)
        canonical = etree.tostring(target, method='c14n', exclusive=canonical_method == EXCLUSIVE_C14N)
        digest.text = base64.b64encode(hashlib.sha256(canonical).digest()).decode()
        signed_info = etree.tostring(info, method='c14n', exclusive=canonical_method == EXCLUSIVE_C14N)
        signature_value.text = base64.b64encode(pkcs1_15.new(self.key).sign(SHA256.new(signed_info))).decode()
        return etree.tostring(root)

    def test_valid_signatures_verify_but_never_establish_trust(self):
        for method in (C14N, EXCLUSIVE_C14N):
            for whole_document in (False, True):
                with self.subTest(method=method, whole_document=whole_document):
                    record = parse_einvoice_xml(self.signed_xml(canonical_method=method, whole_document=whole_document))
                    integrity = record.integrity_check
                    self.assertEqual(integrity.signature_verification_status, 'VALID_UNTRUSTED')
                    self.assertEqual(integrity.trust_chain_status, 'NOT_VALIDATED')
                    self.assertFalse(integrity.is_fully_certified)
                    self.assertTrue(integrity.signature_verification_details[0]['payload_covered'])

    def test_tampered_invoice_is_invalid(self):
        record = parse_einvoice_xml(self.signed_xml().replace(b'<SHDon>1</SHDon>', b'<SHDon>2</SHDon>'))
        self.assertEqual(record.integrity_check.signature_verification_status, 'INVALID')
        self.assertIn('digest mismatch', record.integrity_check.signature_verification_details[0]['reason'])

    def test_tampered_signature_value_is_invalid(self):
        root = etree.fromstring(self.signed_xml())
        value = root.find(f'.//{{{DS}}}SignatureValue')
        signature = bytearray(base64.b64decode(value.text))
        signature[-1] ^= 1
        value.text = base64.b64encode(signature).decode()
        record = parse_einvoice_xml(etree.tostring(root))
        self.assertEqual(record.integrity_check.signature_verification_status, 'INVALID')

    def test_duplicate_ids_and_unsigned_payload_are_rejected(self):
        root = etree.fromstring(self.signed_xml())
        etree.SubElement(root, 'Extra', Id='invoice')
        duplicate = parse_einvoice_xml(etree.tostring(root))
        self.assertEqual(duplicate.integrity_check.signature_verification_status, 'INVALID')
        unrelated = parse_einvoice_xml(self.signed_xml(unrelated=True))
        self.assertEqual(unrelated.integrity_check.signature_verification_status, 'INVALID')
        self.assertIn('does not cover', unrelated.integrity_check.signature_verification_details[0]['reason'])

    def test_external_references_and_unsupported_algorithms_fail_closed(self):
        for source in (self.signed_xml().replace(b'URI="#invoice"', b'URI="https://untrusted.invalid/payload"'),
                       self.signed_xml().replace(RSA_SHA256.encode(), b'http://www.w3.org/2000/09/xmldsig#rsa-sha1'),
                       b'<?outside value?>' + self.signed_xml(),
                       self.signed_xml().replace(b'<HDon>', b'<HDon xml:lang="vi">')):
            with self.subTest(source=source[:50]):
                record = parse_einvoice_xml(source)
                self.assertEqual(record.integrity_check.signature_verification_status, 'UNSUPPORTED')
                self.assertFalse(record.integrity_check.is_fully_certified)

    def test_repaired_xml_cannot_reuse_signature_verification(self):
        record = parse_einvoice_xml(self.signed_xml().replace(b'A &amp; B', b'A & B'))
        self.assertEqual(record.integrity_check.signature_verification_status, 'NOT_VERIFIED')
        self.assertFalse(record.integrity_check.is_fully_certified)

    def test_all_reference_digests_including_timestamp_are_checked(self):
        path = Path(__file__).resolve().parent / 'fixtures' / 'demo.xml'
        root = etree.parse(path).getroot()
        timestamp = next(node for node in root.iter() if etree.QName(node).localname == 'SigningTime')
        timestamp.text = '2026-01-11T00:00:00'
        record = parse_einvoice_xml(etree.tostring(root))
        self.assertEqual(record.integrity_check.signature_verification_status, 'INVALID')
        statuses = [detail['status'] for detail in record.integrity_check.signature_verification_details]
        self.assertIn('INVALID', statuses)
        self.assertIn('VALID_UNTRUSTED', statuses)


if __name__ == '__main__':
    unittest.main()
