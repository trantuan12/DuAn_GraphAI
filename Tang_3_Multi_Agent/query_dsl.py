"""Bounded logical query DSL with strict ontology type-checking and safe Cypher compilation.

Grammar (EBNF, inspired by FinHRM-KG Appendix C and constrained to GraphAI Neo4j ontology):
    query   ::= "?" VAR "." [ ("∃" | "EXISTS") varlist ":" ] formula
    varlist ::= VAR { "," VAR }
    formula ::= conj { ("∨" | "OR") conj }
    conj    ::= literal { ("∧" | "AND") literal }
    literal ::= [ "¬" | "NOT" ] atom
    atom    ::= RELATION [ "⁻¹" | "^-1" ] "(" term "," term ")"
    term    ::= VAR | STRING_LITERAL
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .evidence_retrieval import LABELS, RELATIONSHIPS
from .models import EvidenceContext

# Strict (domain_label, range_label) map aligned with Tang_2_Graph_Engine/Task_2A/schema/.
RELATIONSHIP_SCHEMA: dict[str, tuple[str, str]] = {
    "ISSUED": ("Company", "Invoice"),
    "RECEIVED_BY": ("Invoice", "Company"),
    "USES_BANK": ("Company", "BankAccount"),
    "REGISTERED_AT": ("Company", "Address"),
    "DIRECTS": ("Person", "Company"),
    "SELLER_IN": ("Company", "CommercialTransaction"),
    "BUYER_IN": ("Company", "CommercialTransaction"),
    "DOCUMENTED_BY": ("CommercialTransaction", "Invoice"),
    "SETTLES": ("Payment", "CommercialTransaction"),
    "HAS_ALLOCATION": ("Payment", "PaymentAllocation"),
    "ALLOCATED_TO": ("PaymentAllocation", "Invoice"),
    "HAS_EVENT": ("Company", "BusinessEvent"),
    "HAS_VERSION": ("Invoice", "InvoiceVersion"),
    "PRODUCED": ("IngestionRun", "Invoice"),
    "READ_FROM": ("IngestionRun", "DataSource"),
    "ADJUSTS": ("Invoice", "Invoice"),
    "REFERENCES_PO": ("Invoice", "PurchaseOrder"),
    "FULFILLS": ("GoodsReceipt", "PurchaseOrder"),
    "HAS_INVOICE_TYPE": ("Invoice", "InvoiceType"),
    "ISSUED_VIA": ("Invoice", "IssuanceMode"),
    "OPERATES_IN": ("Company", "Sector"),
    "CLASSIFIED_IN": ("Company", "Sector"),
}

LABEL_KEY_PROPERTY: dict[str, str] = {
    "Company": "tax_id",
    "Invoice": "invoice_key",
    "BankAccount": "account_number",
    "Address": "address_key",
    "Person": "uid",
    "CommercialTransaction": "transaction_key",
    "Payment": "payment_id",
    "PaymentAllocation": "allocation_id",
    "BusinessEvent": "event_id",
    "InvoiceVersion": "version_id",
    "IngestionRun": "run_id",
    "DataSource": "source_id",
    "PurchaseOrder": "po_number",
    "GoodsReceipt": "receipt_number",
    "InvoiceType": "code",
    "IssuanceMode": "code",
    "Sector": "code",
}


class DSLValidationError(ValueError):
    """Raised when a DSL query fails syntax, schema, or type validation."""


@dataclass(frozen=True)
class DSLTerm:
    value: str
    is_var: bool


@dataclass(frozen=True)
class DSLAtom:
    relation: str
    inverse: bool
    left: DSLTerm
    right: DSLTerm
    negated: bool = False
    local_existentials: tuple[str, ...] = ()


@dataclass(frozen=True)
class DSLQuery:
    target_var: str
    existential_vars: tuple[str, ...]
    disjuncts: tuple[tuple[DSLAtom, ...], ...]
    var_types: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledCypher:
    cypher: str
    parameters: dict[str, Any]
    target_label: str
    var_types: dict[str, str]


_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<STRING>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
      | (?P<INV>⁻¹|\^-1)
      | (?P<SYM>[?.:,()∃∧∨¬])
      | (?P<WORD>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<BAD>\S)
    )
    """,
    re.VERBOSE,
)

_MAX_QUERY_LEN = 1200
_MAX_ATOMS = 12


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise DSLValidationError("DSL query must be a non-empty string")
    if len(text) > _MAX_QUERY_LEN:
        raise DSLValidationError(f"DSL query exceeds {_MAX_QUERY_LEN} characters")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            break
        pos = match.end()
        kind = match.lastgroup
        val = match.group(kind)
        if kind == "BAD":
            raise DSLValidationError(f"Unexpected character in DSL: {val!r}")
        if kind == "WORD":
            upper = val.upper()
            if upper == "EXISTS":
                tokens.append(("SYM", "∃"))
            elif upper == "AND":
                tokens.append(("SYM", "∧"))
            elif upper == "OR":
                tokens.append(("SYM", "∨"))
            elif upper == "NOT":
                tokens.append(("SYM", "¬"))
            else:
                tokens.append(("WORD", val))
        else:
            tokens.append((kind, val))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, expected_kind: str | None = None, expected_val: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise DSLValidationError("Unexpected end of DSL query")
        if expected_kind is not None and tok[0] != expected_kind:
            raise DSLValidationError(f"Expected {expected_kind}, got {tok[1]!r}")
        if expected_val is not None and tok[1] != expected_val:
            raise DSLValidationError(f"Expected {expected_val!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def parse_query(self) -> DSLQuery:
        self.take("SYM", "?")
        _, target_var = self.take("WORD")
        self.take("SYM", ".")
        existentials: list[str] = []
        if self.peek() == ("SYM", "∃"):
            self.take("SYM", "∃")
            _, v = self.take("WORD")
            existentials.append(v)
            while self.peek() == ("SYM", ","):
                self.take("SYM", ",")
                _, v = self.take("WORD")
                existentials.append(v)
            self.take("SYM", ":")
        declared = {target_var, *existentials}
        disjuncts: list[tuple[DSLAtom, ...]] = [self.parse_conj(declared)]
        while self.peek() == ("SYM", "∨"):
            self.take("SYM", "∨")
            disjuncts.append(self.parse_conj(declared))
        if self.peek() is not None:
            raise DSLValidationError(f"Unexpected trailing token: {self.peek()[1]!r}")
        return _validate_semantics(DSLQuery(target_var, tuple(existentials), tuple(disjuncts)))

    def parse_conj(self, declared: set[str]) -> tuple[DSLAtom, ...]:
        atoms = [self.parse_literal(declared)]
        while self.peek() == ("SYM", "∧"):
            self.take("SYM", "∧")
            atoms.append(self.parse_literal(declared))
        return tuple(atoms)

    def parse_literal(self, declared: set[str]) -> DSLAtom:
        negated = False
        local_existentials: list[str] = []
        has_paren = False
        if self.peek() == ("SYM", "¬"):
            self.take("SYM", "¬")
            negated = True
            if self.peek() == ("SYM", "("):
                self.take("SYM", "(")
                has_paren = True
            if self.peek() == ("SYM", "∃"):
                self.take("SYM", "∃")
                _, v = self.take("WORD")
                local_existentials.append(v)
                while self.peek() == ("SYM", ","):
                    self.take("SYM", ",")
                    _, v = self.take("WORD")
                    local_existentials.append(v)
                self.take("SYM", ":")
        atom_declared = declared | set(local_existentials)
        _, rel_raw = self.take("WORD")
        relation = rel_raw.upper()
        inverse = False
        if self.peek() is not None and self.peek()[0] == "INV":
            self.take("INV")
            inverse = True
        self.take("SYM", "(")
        left = self.parse_term(atom_declared)
        self.take("SYM", ",")
        right = self.parse_term(atom_declared)
        self.take("SYM", ")")
        if has_paren:
            self.take("SYM", ")")
        return DSLAtom(
            relation=relation,
            inverse=inverse,
            left=left,
            right=right,
            negated=negated,
            local_existentials=tuple(local_existentials),
        )

    def parse_term(self, declared: set[str]) -> DSLTerm:
        tok = self.peek()
        if tok is None:
            raise DSLValidationError("Expected variable or string literal")
        if tok[0] == "STRING":
            self.take("STRING")
            val = tok[1][1:-1].strip()
            if not val:
                raise DSLValidationError("Entity literal must be non-empty")
            return DSLTerm(value=val, is_var=False)
        if tok[0] == "WORD":
            self.take("WORD")
            if tok[1] not in declared:
                raise DSLValidationError(f"Undeclared variable {tok[1]!r}; quote entity constants in double quotes")
            return DSLTerm(value=tok[1], is_var=True)
        raise DSLValidationError(f"Invalid term token: {tok[1]!r}")


def _validate_semantics(query: DSLQuery) -> DSLQuery:
    total_atoms = sum(len(conj) for conj in query.disjuncts)
    if total_atoms == 0 or total_atoms > _MAX_ATOMS:
        raise DSLValidationError(f"Query must contain between 1 and {_MAX_ATOMS} atoms")

    var_types: dict[str, str] = {}
    for conj in query.disjuncts:
        pos_vars: set[str] = set()
        for atom in conj:
            if atom.relation not in RELATIONSHIPS or atom.relation not in RELATIONSHIP_SCHEMA:
                raise DSLValidationError(f"Unknown or disallowed relationship: {atom.relation}")
            dom, rng = RELATIONSHIP_SCHEMA[atom.relation]
            left_label, right_label = (rng, dom) if atom.inverse else (dom, rng)
            if left_label not in LABELS or right_label not in LABELS:
                raise DSLValidationError(f"Disallowed ontology labels for {atom.relation}")
            local_ex = set(atom.local_existentials)
            for term, expected_label in ((atom.left, left_label), (atom.right, right_label)):
                if term.is_var:
                    if term.value in local_ex:
                        continue
                    existing = var_types.get(term.value)
                    if existing is not None and existing != expected_label:
                        raise DSLValidationError(
                            f"Type mismatch for variable {term.value!r}: {existing} vs {expected_label} "
                            f"in {atom.relation}"
                        )
                    var_types[term.value] = expected_label
                    if not atom.negated:
                        pos_vars.add(term.value)
        if query.target_var not in pos_vars:
            raise DSLValidationError(
                f"Target variable {query.target_var!r} must appear in at least one positive atom per branch"
            )
        for atom in conj:
            if atom.negated:
                local_ex = set(atom.local_existentials)
                has_anchor = False
                for term in (atom.left, atom.right):
                    if term.is_var:
                        if term.value in pos_vars:
                            has_anchor = True
                        elif term.value not in local_ex:
                            raise DSLValidationError(
                                f"Negated variable {term.value!r} must be bound by a positive atom in the same branch"
                            )
                    else:
                        has_anchor = True
                if not has_anchor:
                    raise DSLValidationError("Negated existential atom must reference at least one bound variable or constant")
    return DSLQuery(
        target_var=query.target_var,
        existential_vars=query.existential_vars,
        disjuncts=query.disjuncts,
        var_types=var_types,
    )


def parse_dsl(text: str) -> DSLQuery:
    """Parse and strictly type-check a GraphAI logical DSL query."""
    return _Parser(_tokenize(text)).parse_query()


def compile_to_cypher(query: DSLQuery | str, *, limit: int = 50) -> CompiledCypher:
    """Compile a validated DSL query into parameterized read-only Cypher."""
    if not 1 <= limit <= 200:
        raise DSLValidationError("limit must be between 1 and 200")
    parsed = parse_dsl(query) if isinstance(query, str) else query
    params: dict[str, Any] = {"limit": limit}
    p_idx = 0

    def next_param(value: str) -> str:
        nonlocal p_idx
        key = f"p{p_idx}"
        p_idx += 1
        params[key] = value
        return f"${key}"

    target_label = parsed.var_types[parsed.target_var]
    target_prop = LABEL_KEY_PROPERTY[target_label]
    branches: list[str] = []

    for conj in parsed.disjuncts:
        match_clauses: list[str] = []
        where_clauses: list[str] = []
        const_idx = 0

        def term_expr(term: DSLTerm, label: str, *, negated: bool, local_ex: set[str] | None = None) -> str:
            nonlocal const_idx
            if term.is_var:
                is_local = bool(local_ex and term.value in local_ex)
                return f"v_{term.value}:{label}" if (not negated or is_local) else f"v_{term.value}"
            alias = f"c_{const_idx}"
            const_idx += 1
            prop = LABEL_KEY_PROPERTY[label]
            pname = next_param(term.value)
            return f"{alias}:{label} {{{prop}: {pname}}}"

        for atom in conj:
            dom, rng = RELATIONSHIP_SCHEMA[atom.relation]
            src_term, dst_term = (atom.right, atom.left) if atom.inverse else (atom.left, atom.right)
            if not atom.negated:
                src_pat = term_expr(src_term, dom, negated=False)
                dst_pat = term_expr(dst_term, rng, negated=False)
                match_clauses.append(f"MATCH ({src_pat})-[:{atom.relation}]->({dst_pat})")
            else:
                local_ex = set(atom.local_existentials)
                src_pat = term_expr(src_term, dom, negated=True, local_ex=local_ex)
                dst_pat = term_expr(dst_term, rng, negated=True, local_ex=local_ex)
                where_clauses.append(f"NOT EXISTS {{ MATCH ({src_pat})-[:{atom.relation}]->({dst_pat}) }}")

        branch = "\n".join(match_clauses)
        if where_clauses:
            branch += "\nWHERE " + " AND ".join(where_clauses)
        branch += (
            f"\nRETURN DISTINCT elementId(v_{parsed.target_var}) AS node_id, "
            f"v_{parsed.target_var}.{target_prop} AS entity_key, "
            f"coalesce(v_{parsed.target_var}.name, v_{parsed.target_var}.{target_prop}) AS display_name, "
            f"labels(v_{parsed.target_var}) AS labels"
        )
        branches.append(branch)

    cypher = "\nUNION\n".join(branches) + "\nLIMIT $limit"
    return CompiledCypher(
        cypher=cypher,
        parameters=params,
        target_label=target_label,
        var_types=dict(parsed.var_types),
    )


def execute_dsl_on_context(query: DSLQuery | str, context: EvidenceContext) -> list[dict[str, Any]]:
    """Evaluate a validated DSL query symbolically over an in-memory EvidenceContext."""
    parsed = parse_dsl(query) if isinstance(query, str) else query
    nodes_by_id = {node.id: node for node in context.nodes}

    def node_key(node_id: str, label: str) -> str | None:
        node = nodes_by_id.get(node_id)
        if node is None or label not in node.labels:
            return None
        prop = LABEL_KEY_PROPERTY.get(label)
        val = node.properties.get(prop) if prop else None
        return str(val) if val is not None else node.id

    edges_by_rel: dict[str, list[tuple[str, str]]] = {}
    for edge in context.edges:
        edges_by_rel.setdefault(edge.type, []).append((edge.source, edge.target))

    matched_ids: set[str] = set()
    for conj in parsed.disjuncts:
        pos_atoms = [a for a in conj if not a.negated]
        neg_atoms = [a for a in conj if a.negated]
        bindings: list[dict[str, str]] = [{}]

        for atom in pos_atoms:
            dom, rng = RELATIONSHIP_SCHEMA[atom.relation]
            next_bindings: list[dict[str, str]] = []
            for src_id, dst_id in edges_by_rel.get(atom.relation, ()):
                left_id, right_id = (dst_id, src_id) if atom.inverse else (src_id, dst_id)
                left_label, right_label = (rng, dom) if atom.inverse else (dom, rng)
                left_k = node_key(left_id, left_label)
                right_k = node_key(right_id, right_label)
                if left_k is None or right_k is None:
                    continue
                if not atom.left.is_var and left_k != atom.left.value:
                    continue
                if not atom.right.is_var and right_k != atom.right.value:
                    continue
                for env in bindings:
                    if atom.left.is_var and atom.left.value in env and env[atom.left.value] != left_id:
                        continue
                    if atom.right.is_var and atom.right.value in env and env[atom.right.value] != right_id:
                        continue
                    updated = dict(env)
                    if atom.left.is_var:
                        updated[atom.left.value] = left_id
                    if atom.right.is_var:
                        updated[atom.right.value] = right_id
                    next_bindings.append(updated)
            bindings = next_bindings
            if not bindings:
                break

        for env in bindings:
            violated = False
            for atom in neg_atoms:
                dom, rng = RELATIONSHIP_SCHEMA[atom.relation]
                left_label, right_label = (rng, dom) if atom.inverse else (dom, rng)
                local_ex = set(atom.local_existentials)
                for src_id, dst_id in edges_by_rel.get(atom.relation, ()):
                    left_id, right_id = (dst_id, src_id) if atom.inverse else (src_id, dst_id)
                    left_k = node_key(left_id, left_label)
                    right_k = node_key(right_id, right_label)
                    if left_k is None or right_k is None:
                        continue
                    left_ok = (True if atom.left.value in local_ex else (env[atom.left.value] == left_id)) if atom.left.is_var else (left_k == atom.left.value)
                    right_ok = (True if atom.right.value in local_ex else (env[atom.right.value] == right_id)) if atom.right.is_var else (right_k == atom.right.value)
                    if left_ok and right_ok:
                        violated = True
                        break
                if violated:
                    break
            if not violated and parsed.target_var in env:
                matched_ids.add(env[parsed.target_var])

    target_label = parsed.var_types[parsed.target_var]
    results = []
    for nid in sorted(matched_ids):
        node = nodes_by_id[nid]
        key_val = node_key(nid, target_label)
        results.append({
            "node_id": nid,
            "entity_key": key_val,
            "display_name": str(node.properties.get("name") or key_val or nid),
            "labels": list(node.labels),
        })
    return results
