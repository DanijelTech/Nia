"""Data-only research pipeline for real datasets.

Unlike :class:`~nia.research.loop.ResearchLoop`, this pipeline has no
ground-truth mechanism.  It therefore fits on training rows, selects on a
validation split, falsifies and calibrates on held-out rows, and reports the
NIA* terms that are genuinely available.  Causal, transfer, intervention and
cross-mechanism terms are explicitly marked unavailable instead of being
filled with zeros.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.mechanism import Entity, Law, Mechanism, ValidityCondition
from ..discovery.symbolic import (
    SymbolicModel, classify_form, refit_symbolic_model, symbolic_regression_candidates,
)
from ..exploration.hypotheses import GaussianHypothesis, HypothesisSet
from ..memory.store import MemoryStore
from ..metacognition.calibration import (
    CalibrationReport, SplitConformal, gaussian_calibration_report,
)
from ..metacognition.conformal import (
    CovariateShiftConformal, MechanismConformal,
)
from ..metacognition.conflict import conflicting_explanations
from ..metacognition.novelty import NoveltyDetector
from ..optimize.objective import normalized_rmse
from ..research.falsification import falsify_against_data
from ..uncertainty import Distribution
from .adapters import HistoricalDatasetAdapter
from .dataset import Dataset
from .leakage import LeakageReport, run_leakage_checks
from .registry import DatasetRegistry, DatasetRecord


def _vector(value: Any, n: int) -> np.ndarray:
    """Broadcast a scalar model output to the row count."""
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return np.full(n, float(array))
    return array


@dataclass
class DataResearchStep:
    name: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "summary": self.summary, "details": self.details}


@dataclass
class DataResearchResult:
    dataset: str
    steps: list[DataResearchStep] = field(default_factory=list)
    mechanism: Mechanism | None = None
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    posterior: list[float] = field(default_factory=list)
    leakage: dict[str, Any] = field(default_factory=dict)
    falsification: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    conformal: dict[str, Any] = field(default_factory=dict)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    metacognition: dict[str, Any] = field(default_factory=dict)
    terms: dict[str, Any] = field(default_factory=dict)
    registry_record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "steps": [s.to_dict() for s in self.steps],
            "mechanism": self.mechanism.to_dict() if self.mechanism else None,
            "hypotheses": self.hypotheses,
            "posterior": self.posterior,
            "leakage": self.leakage,
            "falsification": self.falsification,
            "calibration": self.calibration,
            "conformal": self.conformal,
            "conflicts": self.conflicts,
            "metacognition": self.metacognition,
            "terms": self.terms,
            "registry_record": self.registry_record,
        }


class DataResearchPipeline:
    def __init__(
        self,
        dataset: Dataset,
        rng: np.random.Generator | None = None,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.2,
        max_nodes: int = 3,
        cap: int = 400,
        falsification_threshold: float = 0.50,
        memory: MemoryStore | None = None,
        registry: DatasetRegistry | None = None,
        dataset_path: str = "",
        stratify_by: str | None = None,
        correlation_threshold: float = 0.999,
        max_rows: int = 32,
    ) -> None:
        if not 0.0 < correlation_threshold <= 1.0:
            raise ValueError("correlation_threshold must lie in (0, 1]")
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        self.dataset = dataset
        self.rng = rng or np.random.default_rng(0)
        self.test_fraction = test_fraction
        self.validation_fraction = validation_fraction
        self.max_nodes = max_nodes
        self.cap = cap
        self.falsification_threshold = falsification_threshold
        self.memory = memory
        self.registry = registry
        self.dataset_path = dataset_path
        self.stratify_by = stratify_by
        self.correlation_threshold = correlation_threshold
        self.max_rows = max_rows
        self._steps: list[DataResearchStep] = []
        self._hypotheses: list[GaussianHypothesis] = []
        self._models: list[SymbolicModel] = []
        self._posterior: np.ndarray | None = None
        self._registry_record: DatasetRecord | None = None

    def _step(self, name: str, summary: str, details: dict[str, Any]) -> None:
        self._steps.append(DataResearchStep(name, summary, details))

    def _matrix(self, dataset: Dataset) -> np.ndarray:
        return dataset.feature_matrix()

    def _concat(self, a: Dataset, b: Dataset) -> Dataset:
        keys = set(a.data) & set(b.data)
        data = {key: np.concatenate([a.data[key], b.data[key]]) for key in keys}
        metadata = dict(a.metadata)
        metadata["concat_rows"] = a.n_rows + b.n_rows
        return Dataset(name=a.name, schema=a.schema, data=data,
                       provenance=a.provenance, metadata=metadata)

    def _wrap(self, model: SymbolicModel, inputs: list[str]) -> GaussianHypothesis:
        def predict(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            matrix = np.atleast_2d(x)
            variables = {name: matrix[:, i] for i, name in enumerate(inputs)}
            return model.predict(variables), model.predictive_std(variables) ** 2
        return GaussianHypothesis(name=str(model.expr), predict=predict)

    def _build_mechanism(self, model: SymbolicModel, dataset: Dataset,
                         evidence_ids: list[str]) -> Mechanism:
        target = dataset.schema.target
        # Only variables that appear in the selected expression become law
        # inputs and structural predictor edges.  Unused schema columns remain
        # available in the data but are not claimed as causes.
        inputs = [name for name in dataset.inputs() if name in model.expr.variables()]
        params: dict[str, Distribution] = {}
        if model.param_name in model.expr.parameters():
            params[model.param_name] = model.parameter_distribution()
        law = Law("discovered_law", inputs, [target], {target: model.expr},
                  params, form=classify_form(model.expr), description=str(model.expr))
        validity = []
        for name in inputs:
            spec = dataset.schema.column(name)
            lo = spec.minimum if spec.minimum is not None else float(np.min(dataset.column(name)))
            hi = spec.maximum if spec.maximum is not None else float(np.max(dataset.column(name)))
            validity.append(ValidityCondition.in_range(name, lo, hi))
        return Mechanism(
            id=f"data_{dataset.name}",
            name=f"Induced law for {dataset.name}",
            domain=f"dataset:{dataset.name}",
            description=f"Symbolically induced law from real measurements: {model.expr}",
            entities=[Entity(name) for name in inputs] + [Entity(target)],
            laws=[law],
            causal_edges=[],
            validity_conditions=validity,
            evidence_ids=list(evidence_ids),
            limitations=[
                "empirically induced from a real dataset; the law is a "
                "functional dependence only and no causal direction is "
                "identified",
                "no ground-truth law is available; calibration and falsification "
                "use held-out rows only",
            ],
            residual_sd=float(np.sqrt(model.rss / max(model.n - 1, 1))),
        )

    def observe(self) -> Dataset:
        adapter = HistoricalDatasetAdapter(self.dataset)
        observed = adapter.observe(self.dataset.n_rows, self.rng)
        dataset = Dataset(
            name=self.dataset.name,
            schema=self.dataset.schema,
            data=observed,
            provenance=self.dataset.provenance,
            metadata={**self.dataset.metadata, "adapter": "historical",
                      "can_intervene": adapter.can_intervene},
        )
        evidence_ids: list[str] = []
        if self.memory is not None:
            evidence = dataset.to_evidence(
                f"dataset_{dataset.name}",
                description=f"real dataset {dataset.name} loaded from {dataset.provenance}",
                max_rows=self.max_rows)
            self.memory.put_evidence(evidence)
            evidence_ids.append(evidence.id)
        record: DatasetRecord | None = None
        if self.registry is not None:
            record = self.registry.register(
                dataset, path=self.dataset_path or dataset.provenance)
            self._registry_record = record
        self._step("observe",
                   f"loaded {dataset.n_rows} real rows with {len(dataset.inputs())} inputs "
                   f"and target {dataset.schema.target!r}",
                   {"rows": dataset.n_rows, "inputs": dataset.inputs(),
                    "target": dataset.schema.target,
                    "units": {c.name: c.unit for c in dataset.schema.columns},
                    "metadata": dict(dataset.metadata),
                    "provenance": dataset.provenance,
                    "can_intervene": adapter.can_intervene,
                    "registry_record": None if record is None else record.to_dict()})
        return dataset

    def run(self) -> DataResearchResult:
        dataset = self.observe()
        inputs = dataset.inputs()
        target = dataset.schema.target

        if self.stratify_by is not None:
            train_idx, validation_idx, test_idx = dataset.stratified_indices(
                self.stratify_by)
            split_kind = f"stratified by {self.stratify_by}"
        else:
            train_idx, validation_idx, test_idx = dataset.split_indices(
                self.test_fraction, self.validation_fraction, self.rng)
            split_kind = "random"
        leakage: LeakageReport = run_leakage_checks(
            dataset, train_idx, test_idx,
            correlation_threshold=self.correlation_threshold)
        self._step("validate",
                   f"leakage checks passed={leakage.passed} "
                   f"({leakage.checks} checks, {len(leakage.findings)} findings)",
                   leakage.to_dict())
        if not leakage.passed:
            raise RuntimeError(f"leakage detected: {[f.message for f in leakage.findings]}")

        train = dataset.subset(train_idx)
        validation = dataset.subset(validation_idx)
        test = dataset.subset(test_idx)
        self._step("split",
                   f"train={train.n_rows}, validation={validation.n_rows}, test={test.n_rows}",
                   {"train": train.n_rows, "validation": validation.n_rows,
                    "test": test.n_rows, "test_fraction": self.test_fraction,
                    "validation_fraction": self.validation_fraction,
                    "split_kind": split_kind})

        variables = {name: train.column(name) for name in inputs}
        ranked = symbolic_regression_candidates(
            variables, train.target(), max_nodes=self.max_nodes, cap=self.cap)
        seen: set[str] = set()
        top: list[SymbolicModel] = []
        for model in ranked:
            key = str(model.expr)
            if key in seen:
                continue
            seen.add(key)
            top.append(model)
            if len(top) >= 5:
                break
        if not top:
            raise RuntimeError("symbolic regression found no admissible model on the real dataset")
        top = [model for model in top if model.expr.variables()]
        if not top:
            raise RuntimeError(
                "symbolic regression found only constant models on the real dataset")
        self._models = top
        self._hypotheses = [self._wrap(model, inputs) for model in top]
        hypothesis_set = HypothesisSet(self._hypotheses)
        validation_matrix = self._matrix(validation)
        self._posterior = hypothesis_set.posterior(
            validation_matrix, validation.target())
        conflicts = conflicting_explanations(
            hypothesis_set, validation_matrix, validation.target())
        self._step("discover",
                   f"generated {len(top)} competing models on {train.n_rows} training rows",
                   {"hypotheses": [
                       {"expression": str(m.expr), "parameter": m.param_value,
                        "r2": m.r2, "bic": m.bic,
                        "posterior": float(self._posterior[i])}
                       for i, m in enumerate(top)]})

        validation_variables = {name: validation_matrix[:, i]
                                for i, name in enumerate(inputs)}
        validation_rmse = [
            normalized_rmse(
                validation.target(),
                _vector(model.predict(validation_variables), validation.n_rows))
            for model in self._models
        ]
        best_index = min(range(len(self._models)),
                         key=lambda i: self._models[i].bic)
        best = self._models[best_index]
        combined = self._concat(train, validation)
        final_model = refit_symbolic_model(
            best, {name: combined.column(name) for name in inputs}, combined.target())
        mechanism = self._build_mechanism(
            final_model, combined,
            [f"dataset_{dataset.name}"] if self.memory is not None else [])
        problems = mechanism.validate()
        if problems:
            raise RuntimeError(f"induced mechanism is malformed: {problems}")
        finite, finite_detail = mechanism.finite_on_validity_grid()
        if not finite:
            raise RuntimeError(
                "induced mechanism is not finite on its declared validity "
                f"grid: {finite_detail}")
        self._step("select",
                   f"selected {final_model.expr} by BIC; validation RMSE and "
                   f"posterior reported",
                   {"posterior": [float(p) for p in self._posterior],
                    "validation_rmse": validation_rmse,
                    "best_expression": str(final_model.expr),
                    "refit_r2": final_model.r2,
                    "complexity": mechanism.complexity(),
                    "conflicts": conflicts})

        test_scale = float(np.std(test.target()))
        if test_scale <= 0.0:
            raise RuntimeError("test target has zero variance; normalized falsification is undefined")
        falsification = falsify_against_data(
            mechanism, test.data, target, threshold=self.falsification_threshold,
            error_scale=test_scale)
        self._step("falsify",
                   f"holdout falsification passed={falsification.passed}; "
                   f"worst relative error {falsification.max_relative_error:.3g}",
                   {"passed": falsification.passed,
                    "max_relative_error": falsification.max_relative_error,
                    "relative_floor": falsification.relative_floor,
                    "error_scale": falsification.error_scale,
                    "counterexamples": [c.to_dict() for c in falsification.counterexamples[:3]]})

        test_matrix = self._matrix(test)
        test_variables = {name: test_matrix[:, i] for i, name in enumerate(inputs)}
        prediction = _vector(final_model.predict(test_variables), test.n_rows)
        predictive_sd = _vector(
            final_model.predictive_std(test_variables), test.n_rows)
        calibration = gaussian_calibration_report(
            test.target(), prediction, predictive_sd)
        validation_prediction = _vector(
            best.predict(validation_variables), validation.n_rows)
        conformal = SplitConformal().calibrate(
            validation.target(), validation_prediction)
        conformal_report: dict[str, Any] = {
            "level": 0.9,
            "quantile": conformal.quantile(0.9),
            "empirical_coverage": conformal.empirical_coverage(
                test.target(), prediction, 0.9),
        }
        mechanism_conformal = MechanismConformal().calibrate(
            mechanism, validation.data)
        conformal_report["mechanism"] = {
            **mechanism_conformal.to_dict(),
            "holdout_coverage": mechanism_conformal.empirical_coverage(
                test.data, 0.9),
        }
        try:
            shift_conformal = CovariateShiftConformal().calibrate(
                validation.target(), validation_prediction,
                self._matrix(validation), self._matrix(test))
            conformal_report["covariate_shift"] = {
                "empirical_coverage": shift_conformal.empirical_coverage(
                    test.target(), prediction, self._matrix(test), 0.9),
                "note": (
                    "diagnostic weighted conformal; not a guarantee when the "
                    "density-ratio model is misspecified"),
            }
        except (ValueError, np.linalg.LinAlgError) as exc:
            conformal_report["covariate_shift"] = {"error": str(exc)}
        metacognition = self._metacognition_summary(train, test, predictive_sd)
        self._step("calibrate",
                   f"ECE={calibration.ece:.4f}; "
                   f"conformal coverage={conformal_report['empirical_coverage']:.3f}; "
                   f"metacognitive statuses={metacognition['status_counts']}",
                   {"calibration": calibration.to_dict(),
                    "conformal": conformal_report,
                    "metacognition": metacognition})

        terms = self._data_terms(mechanism, test, prediction, predictive_sd,
                                  calibration, self._posterior)
        self._step("evaluate",
                   "reported available data-only NIA* terms and explicit "
                   "unavailable terms",
                   {"terms": terms,
                    "unavailable": {
                        "causal": "no ground-truth graph",
                        "transfer": "no shifted environment",
                        "intervention": "no ground-truth SCM",
                        "inconsistency": "no independent reference claims",
                    }})
        return DataResearchResult(
            dataset=dataset.name,
            steps=list(self._steps),
            mechanism=mechanism,
            hypotheses=[{"expression": str(m.expr), "parameter": m.param_value,
                         "r2": m.r2, "bic": m.bic} for m in self._models],
            posterior=[float(p) for p in self._posterior],
            leakage=leakage.to_dict(),
            falsification=falsification.to_dict(),
            calibration=calibration.to_dict(),
            conformal=conformal_report,
            conflicts=conflicts,
            metacognition=metacognition,
            terms=terms,
            registry_record=(None if self._registry_record is None
                             else self._registry_record.to_dict()),
        )

    def _metacognition_summary(self, train: Dataset, test: Dataset,
                               predictive_sd: np.ndarray) -> dict[str, Any]:
        predictive_sd = _vector(predictive_sd, test.n_rows)
        detector = NoveltyDetector(0.01).fit(self._matrix(train))
        pvalues = detector.p_value(self._matrix(test))
        threshold = float(np.median(predictive_sd) * 2.0 + 1e-12)
        statuses = []
        for pvalue, sd in zip(pvalues, predictive_sd):
            if pvalue < 0.01:
                statuses.append("unknown")
            elif sd > threshold:
                statuses.append("uncertain")
            else:
                statuses.append("known")
        return {"novel_fraction": float(np.mean(pvalues < 0.01)),
                "status_counts": {s: statuses.count(s) for s in ("known", "uncertain", "unknown")},
                "epistemic_threshold": threshold,
                "mean_predictive_std": float(np.mean(predictive_sd))}

    def _data_terms(self, mechanism: Mechanism, test: Dataset,
                    prediction: np.ndarray, predictive_sd: np.ndarray,
                    calibration: CalibrationReport, posterior: np.ndarray) -> dict[str, Any]:
        p = np.clip(posterior, 1e-12, None)
        entropy = float(-np.sum(p * np.log(p)))
        exploration = float(entropy / np.log(len(p))) if len(p) > 1 else 0.0
        return {
            "prediction": normalized_rmse(test.target(), prediction),
            "uncertainty": calibration.ece,
            "complexity": mechanism.complexity() / 50.0,
            "exploration": exploration,
            "mean_predictive_std": float(np.mean(predictive_sd)),
        }
