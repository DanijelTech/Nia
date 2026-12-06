"""Induce falsifiable mechanisms from real web tables and claims."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from ..core.compression import design_points
from ..core.evidence import Evidence
from ..core.mechanism import (
    Entity, Law, Mechanism, QualitativeRelation, ValidityCondition,
)
from ..discovery.parametric import (
    constant_bic, parametric_regression,
)
from ..discovery.symbolic import classify_form
from ..memory.store import MemoryStore
from ..observation.claims import Claim
from ..uncertainty import Gaussian
from ..web.claims import extract_web_claims
from ..web.html import WebPage, WebTable
from ..expression import Binary, Const, Expr, Param, Var


@dataclass
class DomainTable:
    name: str
    headers: list[str]
    data: dict[str, np.ndarray]
    source_url: str
    sha256: str
    unit_map: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "headers": list(self.headers),
            "rows": int(len(next(iter(self.data.values())))) if self.data else 0,
            "source_url": self.source_url,
            "sha256": self.sha256,
            "unit_map": dict(self.unit_map),
        }


def _numeric_table(page: WebPage, table: WebTable, index: int,
                   min_rows: int) -> DomainTable | None:
    if len(table.headers) < 2 or len(table.rows) < min_rows:
        return None
    numeric_indices: list[int] = []
    for column, header in enumerate(table.headers):
        values: list[float] = []
        for row in table.rows:
            if column >= len(row):
                values = []
                break
            try:
                values.append(float(row[column].replace(",", "")))
            except ValueError:
                values = []
                break
        if values:
            numeric_indices.append(column)
    if len(numeric_indices) < 2:
        return None
    data: dict[str, np.ndarray] = {}
    unit_map: dict[str, str] = {}
    for column in numeric_indices:
        header = table.headers[column].strip() or f"col_{column}"
        numeric_values: list[float] = []
        for row in table.rows:
            if column >= len(row):
                continue
            try:
                numeric_values.append(float(row[column].replace(",", "")))
            except ValueError:
                continue
        if len(numeric_values) < min_rows:
            continue
        data[header] = np.asarray(numeric_values, dtype=float)
        match = re.search(r"\(([^)]+)\)", header)
        if match:
            unit_map[header] = match.group(1).strip()
    if len(data) < 2:
        return None
    lengths = {len(values) for values in data.values()}
    if len(lengths) != 1:
        return None
    return DomainTable(
        name=f"{page.url}#table{index}", headers=list(data),
        data=data, source_url=page.url, sha256=page.sha256,
        unit_map=unit_map)


class ClaimTableBuilder:
    def __init__(self, min_rows: int = 10) -> None:
        if min_rows < 2:
            raise ValueError("min_rows must be at least 2")
        self.min_rows = min_rows

    def from_page(self, page: WebPage) -> list[DomainTable]:
        tables = []
        for index, table in enumerate(page.tables):
            built = _numeric_table(page, table, index, self.min_rows)
            if built is not None:
                tables.append(built)
        return tables

    def from_pages(self, pages: Iterable[WebPage]) -> list[DomainTable]:
        tables: list[DomainTable] = []
        for page in pages:
            tables.extend(self.from_page(page))
        return tables


def _trivial_law(expr: Expr, params: dict[str, float]) -> bool:
    """Reject identity-like laws that add no explanatory content.

    A single variable, a constant, a pure shift and an identity-scaled
    variable are not mechanisms.  A genuine scaling (slope far from one) or an
    affine law with a non-zero intercept remains admissible.
    """
    if isinstance(expr, (Var, Const, Param)):
        return True
    if isinstance(expr, Binary):
        if expr.op in {"add", "sub"}:
            if isinstance(expr.left, Var) and isinstance(expr.right, Const):
                return True
            if isinstance(expr.right, Var) and isinstance(expr.left, Const):
                return True
            if isinstance(expr.left, Binary) and expr.left.op == "mul":
                left, right = expr.left.left, expr.left.right
                if isinstance(left, Param) and isinstance(right, Var):
                    slope = float(params.get(left.name, 0.0))
                    if abs(slope - 1.0) < 0.05:
                        return True
        if expr.op == "mul":
            if isinstance(expr.left, Param) and isinstance(expr.right, Var):
                return abs(float(params.get(expr.left.name, 0.0)) - 1.0) < 0.05
            if isinstance(expr.right, Param) and isinstance(expr.left, Var):
                return abs(float(params.get(expr.right.name, 0.0)) - 1.0) < 0.05
    return False


class MechanismInducer:
    def __init__(self, min_r2: float = 0.5, max_candidates: int = 10,
                 memory: MemoryStore | None = None,
                 reject_trivial: bool = True) -> None:
        if not 0.0 < min_r2 <= 1.0:
            raise ValueError("min_r2 must lie in (0, 1]")
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        self.min_r2 = min_r2
        self.max_candidates = max_candidates
        self.memory = memory
        self.reject_trivial = reject_trivial

    def _attach_evidence(self, table: DomainTable, mechanism: Mechanism,
                         kind: str = "table") -> str | None:
        if self.memory is None:
            return None
        evidence = Evidence.summarized(
            evidence_id=f"web_{kind}:{mechanism.id}",
            source=f"web:{table.source_url}",
            description=f"{kind} evidence for {mechanism.id}",
            data=table.data,
            context={
                "table": table.name,
                "source_url": table.source_url,
                "sha256": table.sha256,
                "units": dict(table.unit_map),
            })
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence.id)
        return evidence.id

    def _attach_claim_evidence(self, claims: list[Claim], mechanism: Mechanism,
                               kind: str) -> str | None:
        if self.memory is None or not claims:
            return None
        evidence = Evidence(
            id=f"web_claim:{mechanism.id}:{kind}",
            source=claims[0].source,
            description=f"{kind} claim evidence for {mechanism.id}",
            data={},
            context={
                "claims": [claim.to_dict() for claim in claims[:16]],
                "candidate": True,
            })
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence.id)
        return evidence.id

    def induce(self, tables: Iterable[DomainTable], domain: str,
               claims: Iterable[Claim] | None = None) -> list[Mechanism]:
        claims = list(claims or [])
        mechanisms: list[Mechanism] = []
        seen_expressions: set[tuple[str, str]] = set()
        seen_pairs: set[frozenset[str]] = set()
        for table in tables:
            columns = list(table.data)
            if len(columns) < 2:
                continue
            table_claims = [
                claim for claim in claims
                if claim.subject in table.data
                or str(claim.predicate) in table.data
            ]
            for target in reversed(columns):
                inputs = [name for name in columns if name != target]
                variables = {name: table.data[name] for name in inputs}
                target_values = table.data[target]
                try:
                    ranked = parametric_regression(
                        variables, target_values, max_params=3)
                except Exception:
                    continue
                if not ranked:
                    continue
                model = ranked[0]
                if model.r2 < self.min_r2:
                    continue
                if model.bic >= constant_bic(target_values):
                    continue
                if self.reject_trivial and _trivial_law(model.expr, model.params):
                    continue
                used = [name for name in inputs
                        if name in model.expr.variables()]
                if not used:
                    continue
                if len(used) == 1:
                    pair = frozenset((used[0], target))
                    if pair in seen_pairs:
                        continue
                key = (target, str(model.expr))
                if key in seen_expressions:
                    continue
                seen_expressions.add(key)
                identifier = re.sub(
                    r"[^a-z0-9_]+", "_",
                    f"web_{domain}_{target}_{len(mechanisms)}".lower()).strip("_")
                law = model.to_law(
                    f"{identifier}_law", used, target,
                    form=classify_form(model.expr))
                validity = []
                for name in used:
                    values = variables[name]
                    low = float(np.min(values))
                    high = float(np.max(values))
                    if high > low:
                        validity.append(ValidityCondition.in_range(name, low, high))
                unit_map = {
                    name: table.unit_map[name] for name in [*used, target]
                    if name in table.unit_map}
                for claim in table_claims:
                    if (claim.kind == "unit"
                            and claim.subject in unit_map
                            and isinstance(claim.object, str)):
                        unit_map[claim.subject] = claim.object
                mechanism = Mechanism(
                    id=identifier,
                    name=f"Web-induced {target}",
                    domain=domain,
                    description=(
                        f"induced from {table.source_url} "
                        f"({table.sha256[:16]}): {model.expr}"),
                    entities=[Entity(name) for name in dict.fromkeys([*used, target])],
                    laws=[law],
                    causal_edges=[],
                    validity_conditions=validity,
                    unit_map=unit_map,
                    limitations=[
                        "web-derived candidate; requires independent source or "
                        "measurement and aggressive falsification",
                        "functional dependence only; no causal direction is "
                        "identified from a web table",
                        "table induction; units and entity identity are not "
                        "independently validated",
                    ],
                    residual_sd=float(np.sqrt(max(1.0 - model.r2, 0.0))
                                      * float(np.std(target_values))),
                )
                self._attach_evidence(table, mechanism)
                finite, _ = mechanism.finite_on_validity_grid()
                if not finite:
                    continue
                if mechanism.validate():
                    continue
                points = design_points(mechanism)
                if not points:
                    continue
                mechanism.predictions = mechanism.derive_predictions(points[:3])
                if len(used) == 1:
                    seen_pairs.add(frozenset((used[0], target)))
                mechanisms.append(mechanism)
                if len(mechanisms) >= self.max_candidates:
                    return mechanisms
        return mechanisms

    def induce_claims(self, claims: Iterable[Claim],
                      domain: str) -> list[Mechanism]:
        claims = list(claims)
        mechanisms: list[Mechanism] = []
        seen: set[tuple[str, str, str]] = set()
        for claim in claims:
            if claim.kind != "relation":
                continue
            sign = claim.details.get("expected_sign")
            if sign not in {"+", "-", "0"}:
                continue
            subject = claim.subject
            obj = str(claim.object)
            if not obj or subject == obj:
                continue
            key = (subject, obj, str(sign))
            if key in seen:
                continue
            seen.add(key)
            identifier = re.sub(
                r"[^a-z0-9_]+", "_",
                f"claim_{domain}_{subject}_{obj}_{len(mechanisms)}".lower()
            ).strip("_")
            relation = QualitativeRelation(
                subject, obj, str(sign),
                confidence=float(claim.confidence), method="web_claim")
            mechanism = Mechanism(
                id=identifier,
                name=f"Web claim: {subject} -> {obj}",
                domain=domain,
                description=(
                    f"qualitative relation from {claim.source}: "
                    f"{subject} {sign} {obj}"),
                entities=[Entity(subject), Entity(obj)],
                qualitative_relations=[relation],
                causal_edges=[(subject, obj)],
                limitations=[
                    "web-derived qualitative candidate; marginal association, "
                    "not an identified causal effect",
                    "requires independent measurement or intervention before "
                    "quantification",
                ],
            )
            self._attach_claim_evidence([claim], mechanism, "qualitative")
            if mechanism.validate():
                continue
            mechanisms.append(mechanism)

        groups: dict[tuple[str, str], list[Claim]] = {}
        for claim in claims:
            if claim.kind != "record":
                continue
            if not isinstance(claim.object, (int, float)):
                continue
            quantity = claim.details.get("quantity")
            if not isinstance(quantity, str) or not quantity:
                continue
            groups.setdefault((quantity, claim.unit), []).append(claim)
        for (quantity, unit), group in groups.items():
            if len(group) < 2:
                continue
            values = np.asarray([float(claim.object) for claim in group],
                                dtype=float)
            if not np.all(np.isfinite(values)):
                continue
            mean = float(np.mean(values))
            variance = float(np.var(values, ddof=1)) if values.size > 1 else 0.0
            identifier = re.sub(
                r"[^a-z0-9_]+", "_",
                f"claim_constant_{domain}_{quantity}".lower()).strip("_")
            law = Law(
                f"{identifier}_law", [], [quantity],
                {quantity: Param("value")},
                {"value": Gaussian([mean], [[max(variance, 1e-12)]])},
                form="constant",
                description=f"{quantity} = value")
            mechanism = Mechanism(
                id=identifier,
                name=f"Web constant: {quantity}",
                domain=domain,
                description=(
                    f"prose-derived constant from {len(group)} claim(s)"),
                entities=[Entity(quantity)],
                laws=[law],
                causal_edges=[],
                unit_map={quantity: unit} if unit else {},
                limitations=[
                    "prose-derived constant candidate; a measured value is not "
                    "a mechanism of its causes",
                    "requires independent measurement and aggressive "
                    "falsification",
                ],
            )
            self._attach_claim_evidence(group, mechanism, "constant")
            finite, _ = mechanism.finite_on_validity_grid()
            if not finite:
                continue
            if mechanism.validate():
                continue
            mechanism.predictions = mechanism.derive_predictions([{}])
            mechanisms.append(mechanism)
        return mechanisms

    def induce_tables(self, pages: Iterable[WebPage],
                      domain: str) -> list[Mechanism]:
        pages = list(pages)
        tables = ClaimTableBuilder().from_pages(pages)
        claims = [claim for page in pages
                  for claim in extract_web_claims(page)]
        return self.induce(tables, domain, claims=claims)

    def induce_pages(self, pages: Iterable[WebPage],
                     domain: str) -> list[Mechanism]:
        pages = list(pages)
        tables = ClaimTableBuilder().from_pages(pages)
        claims = [claim for page in pages
                  for claim in extract_web_claims(page)]
        mechanisms = self.induce(tables, domain, claims=claims)
        seen = {mechanism.id for mechanism in mechanisms}
        for mechanism in self.induce_claims(claims, domain):
            if mechanism.id not in seen:
                mechanisms.append(mechanism)
                seen.add(mechanism.id)
        return mechanisms
