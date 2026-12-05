"""Induce falsifiable mechanisms from real web tables and claims."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from ..core.compression import design_points
from ..core.mechanism import Entity, Mechanism, ValidityCondition
from ..discovery.parametric import parametric_regression
from ..discovery.symbolic import classify_form
from ..web.html import WebPage, WebTable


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


class MechanismInducer:
    def __init__(self, min_r2: float = 0.5, max_candidates: int = 10) -> None:
        if not 0.0 < min_r2 <= 1.0:
            raise ValueError("min_r2 must lie in (0, 1]")
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        self.min_r2 = min_r2
        self.max_candidates = max_candidates

    def induce(self, tables: Iterable[DomainTable],
               domain: str) -> list[Mechanism]:
        mechanisms: list[Mechanism] = []
        seen: set[tuple[str, str]] = set()
        for table in tables:
            columns = list(table.data)
            if len(columns) < 2:
                continue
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
                used = [name for name in inputs
                        if name in model.expr.variables()]
                if not used:
                    continue
                key = (target, str(model.expr))
                if key in seen:
                    continue
                seen.add(key)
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
                mechanism = Mechanism(
                    id=identifier,
                    name=f"Web-induced {target}",
                    domain=domain,
                    description=(
                        f"induced from {table.source_url} "
                        f"({table.sha256[:16]}): {model.expr}"),
                    entities=[Entity(name) for name in dict.fromkeys([*used, target])],
                    laws=[law],
                    causal_edges=[(name, target) for name in used],
                    validity_conditions=validity,
                    unit_map=unit_map,
                    limitations=[
                        "web-derived candidate; requires independent source or "
                        "measurement and aggressive falsification",
                        "table induction; units and entity identity are not "
                        "independently validated",
                    ],
                    residual_sd=float(np.sqrt(max(1.0 - model.r2, 0.0))
                                      * float(np.std(target_values))),
                )
                points = design_points(mechanism)
                if not points:
                    continue
                mechanism.predictions = mechanism.derive_predictions(points[:3])
                if mechanism.validate():
                    continue
                mechanisms.append(mechanism)
                if len(mechanisms) >= self.max_candidates:
                    return mechanisms
        return mechanisms

    def induce_pages(self, pages: Iterable[WebPage],
                     domain: str) -> list[Mechanism]:
        tables = ClaimTableBuilder().from_pages(pages)
        return self.induce(tables, domain)
