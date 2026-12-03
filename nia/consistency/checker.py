"""Cross-mechanism consistency checking.

Different mechanisms may describe overlapping reality.  Where they make
claims about the same quantity, NIA checks whether those claims are mutually
compatible.  Disjoint credible intervals are not "two perspectives"; they are
a contradiction that must be resolved before either claim can be trusted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from ..core.mechanism import Mechanism
from ..discovery.units import UnitError, law_unit_consistent, parse_unit
from ..uncertainty import Distribution


@dataclass
class QuantityClaim:
    mechanism_id: str
    quantity: str
    value: Distribution
    description: str = ""


@dataclass
class Conflict:
    quantity: str
    claim_a: str
    claim_b: str
    z_score: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {"quantity": self.quantity, "claim_a": self.claim_a,
                "claim_b": self.claim_b, "z_score": self.z_score,
                "explanation": self.explanation}


@dataclass
class ConsistencyReport:
    conflicts: list[Conflict] = field(default_factory=list)
    checked_claims: int = 0
    checked_pairs: int = 0
    checked_predictions: int = 0

    @property
    def is_consistent(self) -> bool:
        return not self.conflicts

    def penalty(self, z_threshold: float = 3.0) -> float:
        """Normalised inconsistency magnitude used by the NIA* objective."""
        if not self.conflicts:
            return 0.0
        return float(sum(max(0.0, c.z_score - z_threshold) / max(z_threshold, 1e-9)
                         for c in self.conflicts))

    def to_dict(self) -> dict[str, Any]:
        return {"is_consistent": self.is_consistent, "checked_claims": self.checked_claims,
                "checked_pairs": self.checked_pairs,
                "checked_predictions": self.checked_predictions,
                "conflicts": [c.to_dict() for c in self.conflicts]}


@dataclass
class UnitFinding:
    kind: str
    mechanism_id: str
    law: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "mechanism_id": self.mechanism_id,
                "law": self.law, "message": self.message}


@dataclass
class UnitConsistencyReport:
    findings: list[UnitFinding] = field(default_factory=list)
    checked_laws: int = 0
    skipped_laws: int = 0

    @property
    def is_consistent(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"is_consistent": self.is_consistent,
                "checked_laws": self.checked_laws,
                "skipped_laws": self.skipped_laws,
                "findings": [finding.to_dict() for finding in self.findings]}


def check_mechanism_units(mechanisms: list[Mechanism]) -> UnitConsistencyReport:
    """Check every declared unit map against the mechanism's laws."""
    findings: list[UnitFinding] = []
    checked = 0
    skipped = 0
    for mechanism in mechanisms:
        if not mechanism.unit_map:
            continue
        units = {}
        for name, text in mechanism.unit_map.items():
            try:
                units[name] = parse_unit(text)
            except UnitError as exc:
                findings.append(UnitFinding(
                    "invalid_unit", mechanism.id, "", f"{name}: {exc}"))
        for law in mechanism.laws:
            required = set(law.inputs) | set(law.outputs) | set(law.params)
            missing = sorted(required - set(units))
            if missing:
                skipped += 1
                findings.append(UnitFinding(
                    "missing_units", mechanism.id, law.name,
                    f"cannot verify law {law.name!r}; missing units for {missing}"))
                continue
            checked += 1
            try:
                consistent = law_unit_consistent(
                    law,
                    {name: units[name] for name in law.inputs},
                    {name: units[name] for name in law.params},
                    {name: units[name] for name in law.outputs},
                )
            except UnitError as exc:
                findings.append(UnitFinding(
                    "unit_error", mechanism.id, law.name, str(exc)))
                continue
            if not consistent:
                findings.append(UnitFinding(
                    "unit_mismatch", mechanism.id, law.name,
                    f"law {law.name!r} is not dimensionally consistent"))
    return UnitConsistencyReport(findings, checked, skipped)


def _mean_var(dist: Distribution) -> tuple[float, float]:
    mean = np.atleast_1d(dist.mean())
    cov = np.atleast_2d(dist.covariance())
    if mean.size != 1:
        raise ValueError("quantity claims must be scalar distributions")
    return float(mean[0]), float(cov[0, 0])


def check_claims(claims: list[QuantityClaim], z_threshold: float = 3.0) -> ConsistencyReport:
    """Compare all claims about the same quantity."""
    grouped: dict[str, list[QuantityClaim]] = {}
    for c in claims:
        grouped.setdefault(c.quantity, []).append(c)
    conflicts: list[Conflict] = []
    pairs = 0
    for quantity, group in grouped.items():
        for a, b in combinations(group, 2):
            pairs += 1
            mu_a, var_a = _mean_var(a.value)
            mu_b, var_b = _mean_var(b.value)
            denom = float(np.sqrt(max(var_a + var_b, 1e-18)))
            z = abs(mu_a - mu_b) / denom
            if z > z_threshold:
                conflicts.append(Conflict(
                    quantity, a.mechanism_id, b.mechanism_id, float(z),
                    f"{a.mechanism_id} claims {mu_a:.4g}+/-{np.sqrt(var_a):.3g} while "
                    f"{b.mechanism_id} claims {mu_b:.4g}+/-{np.sqrt(var_b):.3g} "
                    f"(z={z:.2f} > {z_threshold:g})"))
    return ConsistencyReport(conflicts, len(claims), pairs)


def collect_claims(
    mechanisms: list[Mechanism],
    canonical_map: dict[tuple[str, str], str] | None = None,
) -> list[QuantityClaim]:
    """Extract parameter and property claims from mechanisms.

    ``canonical_map`` maps ``(mechanism_id, parameter_name)`` to a shared
    quantity key so that, e.g., two different mechanisms' ``g`` are compared.
    Without a mapping, parameters are compared by their own name.
    """
    canonical_map = canonical_map or {}
    claims: list[QuantityClaim] = []
    for m in mechanisms:
        for param_key, dist in m.parameter_distributions().items():
            short = param_key.split(".")[-1]
            # Default to the fully qualified law.parameter key.  Shortening it
            # would conflate two different laws that both happen to call a
            # parameter "a" or "p0".
            quantity = canonical_map.get((m.id, short),
                                         canonical_map.get((m.id, param_key), param_key))
            claims.append(QuantityClaim(m.id, quantity, dist, f"{m.id}:{param_key}"))
        for ent in m.entities:
            for prop in ent.properties.values():
                if prop.distribution is not None:
                    quantity = canonical_map.get((m.id, prop.name), f"{ent.name}.{prop.name}")
                    claims.append(QuantityClaim(m.id, quantity, prop.distribution,
                                                f"{m.id}:{ent.name}.{prop.name}"))
    return claims


def check_mechanisms(
    mechanisms: list[Mechanism],
    canonical_map: dict[tuple[str, str], str] | None = None,
    z_threshold: float = 3.0,
) -> ConsistencyReport:
    return check_claims(collect_claims(mechanisms, canonical_map), z_threshold)


def check_prediction_agreement(
    a: Mechanism, b: Mechanism, inputs: dict[str, float],
    rtol: float = 0.05, atol: float = 1e-9,
) -> ConsistencyReport:
    """Compare two mechanisms' predictions on the same valid inputs."""
    ra = a.predict(inputs)
    rb = b.predict(inputs)
    conflicts: list[Conflict] = []
    if ra.valid and rb.valid:
        for out in sorted(set(ra.values) & set(rb.values)):
            va, vb = ra.values[out], rb.values[out]
            if not np.isclose(va, vb, rtol=rtol, atol=atol):
                scale = max(abs(va), abs(vb), atol)
                z = abs(va - vb) / scale
                conflicts.append(Conflict(
                    out, a.id, b.id, float(z),
                    f"prediction for {out!r} differs: {va:.6g} vs {vb:.6g} "
                    f"(relative difference {z:.3g})"))
    both_valid = ra.valid and rb.valid
    return ConsistencyReport(conflicts, 2 if both_valid else 0,
                             len(set(ra.values) & set(rb.values)) if both_valid else 0,
                             checked_predictions=1 if both_valid else 0)
