"""The closed research loop.

Observe -> analyse -> hypothesise -> plan -> verify -> critique -> update ->
generalise.  Each stage is executed with concrete algorithms and its result is
retained, so the final report can be audited step by step.  The loop never
uses the domain's ground truth to *fit*; ground truth is used only to score
the result and to falsify it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..causal.discovery import pc_algorithm
from ..causal.graph import CausalGraph
from ..consistency.checker import (
    Conflict, ConsistencyReport, check_mechanism_units, check_mechanisms,
    check_prediction_agreement,
)
from ..core.evidence import Evidence
from ..core.mechanism import Entity, Law, Mechanism, Prediction, ValidityCondition
from ..core.network import MechanismNetwork, SharedStructure
from ..discovery.invariance import invariant_causal_prediction
from ..discovery.symbolic import (
    SymbolicModel, classify_form, refit_symbolic_model,
    symbolic_regression_candidates,
)
from ..domains.base import TabularDomain
from ..domains.electrical import OhmDomain
from ..domains.ideal_gas import IdealGasDomain
from ..exploration.active import select_experiment
from ..exploration.hypotheses import GaussianHypothesis, HypothesisSet
from ..memory.store import MemoryStore
from ..metacognition.calibration import CalibrationReport, gaussian_calibration_report
from ..metacognition.novelty import NoveltyDetector
from ..metacognition.understanding_assessment import explanatory_depth_from_sources
from ..optimize.objective import (
    NIAObjective,
    ObjectiveResult,
    ObjectiveTerms,
    ObjectiveWeights,
    mechanism_intervention_error,
    normalized_rmse,
    predict_rows,
    structural_hamming_distance,
)
from ..resources import ResourceGovernor
from ..uncertainty import Distribution
from .agenda import ResearchAgenda, ResearchQuestion
from .execution import ExperimentAdapter, ResearchExecutor, ResearchOutcome
from .falsification import FalsificationReport, falsify, falsify_against_data


@dataclass
class ResearchStep:
    name: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "summary": self.summary, "details": self.details}


@dataclass
class ResearchResult:
    domain: str
    steps: list[ResearchStep] = field(default_factory=list)
    discovered_mechanism: Mechanism | None = None
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    posterior: list[float] = field(default_factory=list)
    objective: ObjectiveResult | None = None
    calibration: dict[str, Any] | None = None
    metacognition: dict[str, Any] | None = None
    falsification: dict[str, Any] | None = None
    shared_structure: dict[str, Any] | None = None
    unification: dict[str, Any] | None = None
    cross_domain_transfer: dict[str, Any] | None = None
    understanding: dict[str, Any] | None = None
    next_question: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "steps": [s.to_dict() for s in self.steps],
            "discovered_mechanism": self.discovered_mechanism.to_dict() if self.discovered_mechanism else None,
            "hypotheses": self.hypotheses,
            "posterior": self.posterior,
            "objective": self.objective.to_dict() if self.objective else None,
            "calibration": self.calibration,
            "metacognition": self.metacognition,
            "falsification": self.falsification,
            "shared_structure": self.shared_structure,
            "unification": self.unification,
            "cross_domain_transfer": self.cross_domain_transfer,
            "understanding": self.understanding,
            "next_question": self.next_question,
        }


class ResearchLoop:
    def __init__(
        self,
        domain: TabularDomain,
        memory: MemoryStore | None = None,
        network: MechanismNetwork | None = None,
        weights: ObjectiveWeights | None = None,
        rng: np.random.Generator | None = None,
        n_train: int = 300,
        n_holdout: int = 300,
        n_per_env: int = 150,
        n_envs: int = 4,
        n_init: int = 40,
        governor: ResourceGovernor | None = None,
    ):
        self.domain = domain
        self.memory = memory or MemoryStore()
        self.network = network or MechanismNetwork()
        self.weights = weights or ObjectiveWeights()
        self.rng = rng or np.random.default_rng(0)
        self.n_train = n_train
        self.n_holdout = n_holdout
        self.n_per_env = n_per_env
        self.n_envs = n_envs
        self.n_init = n_init
        self.governor = governor or ResourceGovernor()
        self._reference_ids: list[str] = []
        for reference in (OhmDomain().ground_truth_mechanism(),
                          IdealGasDomain().ground_truth_mechanism()):
            if reference.id not in self.network:
                self.network.add(reference)
            try:
                self.memory.get(reference.id)
            except KeyError:
                self.memory.put_mechanism(reference, tier=1, salience=3.0,
                                          provenance="core principle")
            self._reference_ids.append(reference.id)
        self._gt = domain.ground_truth_mechanism()
        self._steps: list[ResearchStep] = []
        self._train: dict[str, np.ndarray] | None = None
        self._holdout: dict[str, np.ndarray] | None = None
        self._envs: list[dict[str, np.ndarray]] = []
        self._models: list[SymbolicModel] = []
        self._candidate_parents: list[str] | None = None
        self._hypotheses: list[GaussianHypothesis] = []
        self._hypothesis_set: HypothesisSet | None = None
        self._posterior: np.ndarray | None = None
        self._experiment: dict[str, float] | None = None
        self._verification: dict[str, np.ndarray] | None = None
        self._mechanism: Mechanism | None = None
        self._final_model: SymbolicModel | None = None
        self._initial: dict[str, np.ndarray] | None = None
        self._invariance: dict[str, Any] | None = None
        self._consistency = ConsistencyReport([], 0, 0)
        self._falsification: FalsificationReport | None = None
        self._calibration: CalibrationReport | None = None
        self._metacognition: dict[str, Any] | None = None
        self._transfer_error: float | None = None
        self._shared: SharedStructure | None = None
        self._unification: dict[str, Any] | None = None
        self._cross_domain_transfer: dict[str, Any] | None = None
        self._hypothesis_evidence_id: str | None = None
        self._verification_prediction: Prediction | None = None
        self._verification_supported = False
        self._understanding: dict[str, Any] | None = None
        self._next_question: dict[str, Any] | None = None

    def _step(self, name: str, summary: str, details: dict[str, Any]) -> None:
        self._steps.append(ResearchStep(name, summary, details))

    # -- 1. observation ------------------------------------------------------
    def observe(self) -> None:
        self.memory.enforce_budget(self.governor)
        d = self.domain
        self._train = d.sample(self.n_train, self.rng)
        self._holdout = d.sample(self.n_holdout, self.rng)
        self._envs = d.environments(self.n_per_env, self.rng, self.n_envs)
        ev = Evidence.summarized(
            evidence_id=f"ev_{d.name}_train", source=f"synthetic:{d.name}",
            description="training observations",
            data=self._train,
            context={"environment": "train", "n": self.n_train})
        self.memory.put_evidence(ev)
        self._step("observe",
                   f"collected {self.n_train} training and {self.n_holdout} holdout rows, "
                   f"{len(self._envs)} shifted environments",
                   {"evidence_id": ev.id, "variables": list(self._train)})

    # -- 2. analysis ---------------------------------------------------------
    def analyze(self) -> None:
        assert self._train is not None
        out = self.domain.output
        icp = invariant_causal_prediction(self._envs, out, self.domain.inputs, alpha=0.01)
        log_icp = None
        all_positive = all(np.all(env[k] > 0)
                           for env in self._envs for k in self.domain.inputs + [out])
        if all_positive:
            log_envs = [{k: np.log(v) for k, v in env.items()} for env in self._envs]
            log_icp = invariant_causal_prediction(log_envs, out, self.domain.inputs, alpha=0.01)
        icp_parents = (log_icp.estimated_parents if log_icp and log_icp.estimated_parents
                       else icp.estimated_parents)
        icp_source = "ICP (invariant causal prediction)"
        if log_icp is not None and log_icp.scores:
            max_score = max(log_icp.scores.values())
            near_best: list[frozenset[str]] = [
                subset for subset, score in log_icp.scores.items()
                if subset and score >= max_score - 0.01
            ]
            if near_best:
                # Prefer the smallest set that is within one point of the
                # best pooled R^2.  This rejects a distractor that adds only
                # noise-level fit while still admitting the second true parent
                # when omitting it costs a large amount of explanatory power.
                chosen: frozenset[str] | None = None
                chosen_key: tuple[int, float] | None = None
                for subset in near_best:
                    key = (len(subset), -log_icp.scores[subset])
                    if chosen_key is None or key < chosen_key:
                        chosen = subset
                        chosen_key = key
                if chosen is not None:
                    best = set(chosen)
                    current = set(log_icp.estimated_parents)
                    best_score = float(log_icp.scores[chosen])
                    current_score = float(
                        log_icp.scores.get(frozenset(current), 0.0))
                    if not current or (current < best
                                       and best_score > current_score + 0.05):
                        icp_parents = best
                        icp_source = (
                            "ICP parsimonious best predictive invariant set")
        combined = {k: np.concatenate([e[k] for e in self._envs])
                    for k in self._envs[0]}
        pdag = pc_algorithm(combined, alpha=0.01)
        pc_parents = set(pdag.neighbors(out)) if out in pdag.nodes else set()
        source = icp_source if icp_parents else "PC skeleton (ICP inconclusive)"
        parents = icp_parents or pc_parents
        if parents:
            # Preserve the domain's declared input order.  The symbolic grammar
            # is order-sensitive at its enumeration cap, so re-sorting would
            # make an otherwise identical analysis choose a different law.
            self._candidate_parents = [name for name in self.domain.inputs
                                       if name in parents]
            used_parents = self._candidate_parents
            parent_source = source
        else:
            # A domain with no identifiable parent still has to be modelled;
            # fall back to every declared input and say so explicitly.
            self._candidate_parents = list(self.domain.inputs)
            used_parents = self._candidate_parents
            parent_source = "all declared inputs (no parent set identified)"
        output_variance = float(np.var(self._train[out]))
        note = ("log-linear invariance test used because all quantities are positive; "
                "a linear test cannot represent multiplicative laws. "
                "If ICP is inconclusive, PC associations are used only as candidate "
                "parents and the causal direction is tested later by intervention."
                if log_icp is not None else
                "linear invariance test only; absence of an invariant set is inconclusive")
        self._step("analyze",
                   f"candidate predictors = {sorted(used_parents)} from {parent_source}; "
                   f"output variance = {output_variance:.4g}",
                   {"estimated_parents": sorted(parents), "source": source,
                    "used_parents": sorted(used_parents),
                    "used_parent_source": parent_source,
                    "linear_icp_parents": sorted(icp.estimated_parents),
                    "log_linear_icp_parents": sorted(log_icp.estimated_parents) if log_icp else None,
                    "log_linear_best_set": (sorted(log_icp.best_set)
                                            if log_icp and log_icp.best_set
                                            else None),
                    "pc_parents": sorted(pc_parents),
                    "invariant_sets": [sorted(s) for s in icp.invariant_sets],
                    "explanation": icp.explanation,
                    "note": note,
                    "output_variance": output_variance,
                    "gap": "no mechanism explains the output yet"})

    # -- 3. hypothesis generation -------------------------------------------
    def hypothesize(self) -> None:
        assert self._train is not None
        out = self.domain.output
        n_init = min(self.n_init, self.n_train)
        self._initial = {k: v[:n_init] for k, v in self._train.items()}
        predictors = self._candidate_parents or list(self.domain.inputs)
        if not predictors:
            raise RuntimeError("hypothesis generation needs at least one candidate predictor")
        variables = {k: self._initial[k] for k in predictors}
        ranked = symbolic_regression_candidates(variables, self._initial[out],
                                                max_nodes=4, cap=800)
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
            raise RuntimeError("symbolic regression found no admissible hypothesis")
        self._models = top
        self._hypotheses = [self._wrap(model) for model in top]
        self._hypothesis_set = HypothesisSet(self._hypotheses)
        self._posterior = self._hypothesis_set.posterior(self._matrix(self._initial), self._initial[out])
        self._step("hypothesize",
                   f"generated {len(top)} competing mechanisms and scored them by BIC",
                   {"predictors": predictors,
                    "hypotheses": [
                       {"expression": str(m.expr), "parameter": m.param_value,
                        "r2": m.r2, "bic": m.bic,
                        "posterior": float(self._posterior[i])}
                       for i, m in enumerate(top)]})
        hypothesis_evidence = Evidence(
            id=f"ev_{self.domain.name}_hypotheses",
            source="research_loop",
            description="competing hypotheses and their selection rationale",
            data={},
            context={
                "source": "hypothesis_search",
                "alternatives": [str(model.expr) for model in top],
                "posterior": [float(value) for value in self._posterior],
                "selection": "BIC ranking plus posterior weighting",
                "selected": str(top[0].expr),
                "rejected": [str(model.expr) for model in top[1:]],
                "assumption": (
                    "the bounded symbolic grammar is an approximation, not a "
                    "claim that the true law is in the grammar"),
            })
        self.memory.put_evidence(hypothesis_evidence)
        self._hypothesis_evidence_id = hypothesis_evidence.id

    def _matrix(self, data: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([data[k] for k in self.domain.inputs])

    @staticmethod
    def _concat(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        keys = set(a) | set(b)
        return {k: np.concatenate([np.asarray(a.get(k, [])), np.asarray(b.get(k, []))])
                for k in keys}

    def _wrap(self, model: SymbolicModel) -> GaussianHypothesis:
        names = list(self.domain.inputs)

        def predict(x: np.ndarray, model: SymbolicModel = model) -> tuple[np.ndarray, np.ndarray]:
            x = np.atleast_2d(x)
            variables = {n: x[:, i] for i, n in enumerate(names)}
            mu = model.predict(variables)
            sd = model.predictive_std(variables)
            return mu, sd ** 2

        return GaussianHypothesis(name=str(model.expr), predict=predict)

    # -- 3b. functional invariance test --------------------------------------
    def test_invariance(self) -> None:
        """Refit the leading functional form per environment and test stability.

        This is a nonlinear analogue of ICP: the *form* is held fixed and only
        its constant is estimated in each environment.  A causal law should
        keep that constant; a spurious fit should not.
        """
        assert self._posterior is not None and self._initial is not None
        best = self._models[int(np.argmax(self._posterior))]
        estimates = []
        for env in self._envs:
            try:
                refit = refit_symbolic_model(best, {k: env[k] for k in self.domain.inputs},
                                             env[self.domain.output])
                estimates.append(float(refit.param_value))
            except ValueError:
                estimates.append(float("nan"))
        finite = [e for e in estimates if np.isfinite(e)]
        if not finite:
            self._invariance = {"invariant": False, "estimates": estimates,
                                "max_relative_deviation": None}
            self._step("test_invariance",
                       "could not refit the leading form in any environment",
                       self._invariance)
            return
        pooled = float(np.mean(finite))
        max_rel = max(abs(e - pooled) / (abs(pooled) + 1e-12) for e in finite)
        invariant = max_rel <= 0.10
        self._invariance = {"invariant": invariant, "estimates": estimates,
                            "pooled": pooled, "max_relative_deviation": float(max_rel)}
        self._step("test_invariance",
                   f"functional constant stable across environments = {invariant} "
                   f"(max relative deviation {max_rel:.3g})",
                   self._invariance)

    # -- 4. experiment planning ---------------------------------------------
    def plan(self) -> None:
        assert self._hypotheses and self._posterior is not None
        grid = self.domain.design_grid(per_dim=4)
        candidates = [np.array([[p[k] for k in self.domain.inputs]]) for p in grid]
        best, scores = select_experiment(candidates, self._hypotheses, self._posterior,
                                         n_samples=2000, rng=self.rng)
        self._experiment = {k: float(best[0, i]) for i, k in enumerate(self.domain.inputs)}
        top = sorted(scores, key=lambda t: t[1], reverse=True)[:3]
        self._step("plan",
                   f"selected experiment at {self._experiment} by expected information gain",
                   {"experiment": self._experiment,
                    "top_eig": [{"point": {k: float(c[0, i]) for i, k in enumerate(self.domain.inputs)},
                                 "eig": float(s)} for c, s in top]})

    # -- 5. verification -----------------------------------------------------
    def verify(self) -> None:
        assert self._experiment is not None and self._hypothesis_set is not None
        point = self._experiment
        bounds = {k: (v, v) for k, v in point.items()}
        obs = self.domain.sample(25, self.rng, bounds=bounds)
        x = np.tile(np.array([[point[k] for k in self.domain.inputs]]), (25, 1))
        y = obs[self.domain.output]
        posterior = self._hypothesis_set.posterior(x, y)
        self._posterior = posterior
        best_idx = int(np.argmax(posterior))
        best = self._models[best_idx]
        variables = {k: x[:, i] for i, k in enumerate(self.domain.inputs)}
        mu = best.predict(variables)
        sd = best.predictive_std(variables)
        coverage = float(np.mean(np.abs(y - mu) <= 1.96 * sd))
        prediction = Prediction(
            statement=f"{self.domain.output} at {point}",
            inputs=point, expected={self.domain.output: float(mu[0])},
            interval={self.domain.output: (float(mu[0] - 1.96 * sd[0]),
                                           float(mu[0] + 1.96 * sd[0]))})
        supported = prediction.check({self.domain.output: float(np.mean(y))})
        self._verification_prediction = prediction
        self._verification_supported = supported
        self._verification = obs
        self._step("verify",
                   f"experiment confirmed the leading hypothesis={supported}; "
                   f"95% interval coverage on 25 replicates = {coverage:.2f}",
                   {"posterior": [float(p) for p in posterior],
                    "best_expression": str(best.expr),
                    "coverage": coverage, "prediction_supported": supported})

    # -- 6. critique / falsification ----------------------------------------
    def critique(self) -> None:
        assert self._posterior is not None and self._holdout is not None
        assert self._train is not None and self._verification is not None
        best = self._models[int(np.argmax(self._posterior))]
        full = self._concat(self._train, self._verification)
        final_model = refit_symbolic_model(best, {k: full[k] for k in self.domain.inputs},
                                           full[self.domain.output])
        self._final_model = final_model
        evidence_ids = [f"ev_{self.domain.name}_train"]
        if self._hypothesis_evidence_id is not None:
            evidence_ids.append(self._hypothesis_evidence_id)
        mechanism = self._build_mechanism(final_model, evidence_ids)
        report = falsify(mechanism, self.domain, n_candidates=800, rng=self.rng)
        data_report = falsify_against_data(mechanism, self._holdout,
                                           self.domain.output, threshold=0.10)
        if not report.passed:
            mechanism.limitations.append("fails the active falsification search")
            mechanism.counter_evidence.extend(c.explanation for c in report.counterexamples[:3])
        if not data_report.passed:
            mechanism.limitations.append("holdout contains points outside the fitted law's tolerance")
        self._mechanism = mechanism
        self._falsification = report
        self._step("critique",
                   f"active falsification {'passed' if report.passed else 'FAILED'}: "
                   f"worst relative error {report.max_relative_error:.3g}",
                   {"passed": report.passed,
                    "max_relative_error": report.max_relative_error,
                    "counterexamples": [c.to_dict() for c in report.counterexamples[:3]],
                    "holdout_passed": data_report.passed})

    def _build_mechanism(self, model: SymbolicModel, evidence_ids: list[str]) -> Mechanism:
        out = self.domain.output
        # The law and its causal edges must describe what the induced
        # expression actually uses, not every input the domain happens to
        # expose.  Otherwise the mechanism overclaims causes it never fitted.
        used = [name for name in self.domain.inputs if name in model.expr.variables()]
        has_param = model.param_name in model.expr.parameters()
        params: dict[str, Distribution] = {}
        if has_param:
            params[model.param_name] = model.parameter_distribution()
        law = Law("discovered_law", used, [out], {out: model.expr},
                  params, form=classify_form(model.expr), description=str(model.expr))
        entities = [Entity(k) for k in used] + [Entity(out)]
        validity = [ValidityCondition.in_range(k, lo, hi)
                    for k, (lo, hi) in self.domain.bounds.items() if k in used]
        return Mechanism(
            id=f"discovered_{self.domain.name}",
            name=f"Induced law for {self.domain.name}",
            domain=self.domain.name,
            description=f"Symbolically induced law: {model.expr}",
            entities=entities, laws=[law],
            causal_edges=[(k, out) for k in used],
            validity_conditions=validity, evidence_ids=list(evidence_ids),
            limitations=["empirically induced; functional form not derived from first principles"],
            residual_sd=float(np.sqrt(model.rss / max(model.n - 1, 1))))

    # -- 7. update -----------------------------------------------------------
    def update(self) -> None:
        assert self._mechanism is not None and self._verification is not None
        assert self._posterior is not None, "verify() must run before update()"
        ev = Evidence.summarized(
            evidence_id=f"ev_{self.domain.name}_verify",
            source=f"synthetic:{self.domain.name}",
            description="active experiment at the selected design point",
            data=self._verification,
            context={
                "environment": "verify",
                "role": "test",
                "point": self._experiment,
                "simulated": True,
                "independent_source": False,
            })
        self.memory.put_evidence(ev)
        if ev.id not in self._mechanism.evidence_ids:
            self._mechanism.evidence_ids.append(ev.id)
        if self._verification_prediction is not None:
            self._verification_prediction.status = (
                "supported" if self._verification_supported else "refuted")
            self._verification_prediction.supporting_evidence = [ev.id]
            existing = {prediction.statement
                        for prediction in self._mechanism.predictions}
            if self._verification_prediction.statement not in existing:
                self._mechanism.predictions.append(
                    self._verification_prediction)
        compression = self._mechanism.compressed()
        if compression.accepted:
            self._mechanism = compression.mechanism
        problems = self._mechanism.validate()
        if problems:
            raise RuntimeError(f"induced mechanism is malformed: {problems}")
        self.network.add(self._mechanism)
        salience = 1.0 + float(np.max(self._posterior))
        self.memory.put_mechanism(self._mechanism, tier=3, salience=salience,
                                  provenance=self.domain.name)
        promoted: list[str] = []
        self.memory.enforce_budget(self.governor)
        gt_claims = self._gt.parameter_distributions()
        discovered_params = list(self._mechanism.parameter_distributions())
        reference_params = list(gt_claims)
        canonical: dict[tuple[str, str], str] = {}
        if len(discovered_params) == 1 and len(reference_params) == 1:
            # Both sides expose one free constant; compare it under a shared
            # canonical quantity name.
            canonical[(self._mechanism.id, discovered_params[0].split(".")[-1])] = \
                "proportionality_constant"
            canonical[(self._gt.id, reference_params[0].split(".")[-1])] = \
                "proportionality_constant"
        claim_report = check_mechanisms([self._mechanism, self._gt], canonical_map=canonical)

        # Parameter claims alone are vacuous when the discovered law has no free
        # parameter (e.g. I = V/R).  Prediction agreement is therefore checked
        # as well, so an independently correct but differently shaped law is
        # still detected.
        mechanism_inputs = {i for law in self._mechanism.laws for i in law.inputs}
        reference_inputs = {i for law in self._gt.laws for i in law.inputs}
        provided = set(self.domain.inputs)
        if not (mechanism_inputs <= provided and reference_inputs <= provided):
            raise RuntimeError("discovered and reference mechanisms require inputs "
                               "that the domain does not provide")
        conflicts = list(claim_report.conflicts)
        checked_pairs = claim_report.checked_pairs
        prediction_points = []
        for fraction in (0.25, 0.5, 0.75):
            point = {k: lo + (hi - lo) * fraction
                     for k, (lo, hi) in self.domain.bounds.items()}
            agreement = check_prediction_agreement(self._mechanism, self._gt, point)
            conflicts.extend(agreement.conflicts)
            checked_pairs += agreement.checked_pairs
            prediction_points.append(point)
        unique: dict[tuple[str, str, str], Conflict] = {}
        for conflict in conflicts:
            unique[(conflict.quantity, conflict.claim_a, conflict.claim_b)] = conflict
        self._consistency = ConsistencyReport(
            list(unique.values()), claim_report.checked_claims, checked_pairs,
            checked_predictions=len(prediction_points))
        unit_report = check_mechanism_units([self._mechanism, self._gt])
        if not unit_report.is_consistent:
            self._mechanism.limitations.append("unit consistency check failed")
        self._step("update",
                   f"stored mechanism {self._mechanism.id!r} (promotion deferred to the understanding gate); "
                   f"consistency with independent reference = {self._consistency.is_consistent}",
                   {"mechanism_id": self._mechanism.id,
                    "complexity": self._mechanism.complexity(),
                    "promoted": self._mechanism.id in promoted,
                    "compression": compression.to_dict(),
                    "prediction_points_checked": len(prediction_points),
                    "consistency": self._consistency.to_dict(),
                    "unit_consistency": unit_report.to_dict()})

    # -- 8. generalisation ---------------------------------------------------
    def generalize(self) -> None:
        assert self._mechanism is not None and self._envs
        out = self.domain.output
        transfer = self._envs[-1]
        self._transfer_error = normalized_rmse(transfer[out], predict_rows(self._mechanism, transfer, out))
        reference_id = next((rid for rid in self._reference_ids if rid != self._gt.id),
                            self._reference_ids[0])
        shared = self.network.find_shared_structure(self._mechanism.id, reference_id)
        if shared.score >= 0.5:
            self.memory.link(self._mechanism.id, reference_id, "analogous_to")
        self._shared = shared
        principle = self.network.unify(self._mechanism.id, reference_id)
        if principle is not None:
            if reference_id == "gt_ideal_gas":
                reference_domain: TabularDomain | None = IdealGasDomain()
            elif reference_id == "gt_ohm":
                reference_domain = OhmDomain()
            else:
                reference_domain = None
            if reference_domain is not None:
                transfer_rng = np.random.default_rng(0)
                train = reference_domain.sample(300, transfer_rng)
                holdout = reference_domain.sample(300, transfer_rng)
                cross_transfer = principle.transfer(train, holdout)
                self._unification = principle.to_dict()
                self._cross_domain_transfer = cross_transfer.to_dict()
        transfer_summary = (
            f"; cross-domain transfer error = {self._cross_domain_transfer['transfer_error']:.3g}"
            if self._cross_domain_transfer is not None else
            "; no transferable role principle")
        self._step("generalize",
                   f"transfer error on a shifted environment = {self._transfer_error:.3g}; "
                   f"cross-domain structural similarity = {shared.score:.2f}"
                   f"{transfer_summary}",
                   {"transfer_error": self._transfer_error,
                    "reference_mechanism": reference_id,
                    "shared_score": shared.score,
                    "shared_forms": sorted(shared.common_law_forms),
                    "explanation": shared.explanation,
                    "unification": self._unification,
                    "cross_domain_transfer": self._cross_domain_transfer})

    # -- 9. objective & metacognition ---------------------------------------
    def evaluate(self) -> ObjectiveResult:
        assert self._mechanism is not None and self._holdout is not None
        assert self._final_model is not None, "critique() must run before evaluate()"
        assert self._posterior is not None, "verify() must run before evaluate()"
        assert self._transfer_error is not None, "generalize() must run before evaluate()"
        out = self.domain.output
        holdout = self._holdout
        prediction_error = normalized_rmse(holdout[out], predict_rows(self._mechanism, holdout, out))
        true_graph = CausalGraph(list(self._gt.entity_names()), set(self._gt.causal_edges))
        est_graph = CausalGraph(list(self._mechanism.entity_names()), set(self._mechanism.causal_edges))
        causal_error = structural_hamming_distance(true_graph, est_graph)
        first = self.domain.inputs[0]
        lo, hi = self.domain.bounds[first]
        intervention = {first: 0.5 * (lo + hi)}
        intervention_error = mechanism_intervention_error(
            self._gt, self._mechanism, self.domain, intervention, [out],
            n_samples=300, rng=self.rng)
        intervention_evidence = Evidence(
            id=f"ev_{self.domain.name}_intervention",
            source="research_loop",
            description="evaluated a simulated do-operation on the mechanism",
            data={},
            context={
                "source": "intervention",
                "intervention": intervention,
                "design": "do",
                "controlled": True,
                "simulated": True,
                "independent_source": False,
                "error": intervention_error,
                "query": [out],
            })
        self.memory.put_evidence(intervention_evidence)
        if intervention_evidence.id not in self._mechanism.evidence_ids:
            self._mechanism.evidence_ids.append(intervention_evidence.id)
        if self._cross_domain_transfer is not None:
            transfer_evidence = Evidence(
                id=f"ev_{self.domain.name}_transfer",
                source="research_loop",
                description="evaluated cross-domain transfer of the shared principle",
                data={},
                context={
                    "source": "transfer",
                    "transfer": dict(self._cross_domain_transfer),
                    "simulated": True,
                    "independent_source": False,
                })
            self.memory.put_evidence(transfer_evidence)
            if transfer_evidence.id not in self._mechanism.evidence_ids:
                self._mechanism.evidence_ids.append(transfer_evidence.id)
        try:
            failure_conditions = [
                condition.to_dict()
                for condition in self._mechanism.generate_falsifying_conditions()
                .conditions
            ]
        except (ValueError, KeyError):
            failure_conditions = []
        reasoning = Evidence(
            id=f"ev_{self.domain.name}_reasoning",
            source="research_loop",
            description="reasoning trace, assumptions and failure conditions",
            data={},
            context={
                "source": "reasoning_trace",
                "steps": [{"name": step.name, "summary": step.summary}
                          for step in self._steps],
                "assumptions": [
                    "observational data; causal edges are structural hypotheses",
                    "the bounded symbolic grammar approximates, but does not "
                    "guarantee, the true law",
                    "validity conditions are the declared domain bounds",
                    "active falsification uses the domain simulation as an "
                    "oracle, not as independent field evidence",
                ],
                "method": (
                    "ICP/PC -> competing symbolic hypotheses -> invariance -> "
                    "expected information gain -> verify -> falsify -> "
                    "consistency -> cross-domain transfer"),
                "conclusion": (
                    "the selected law is the best supported hypothesis on this "
                    "simulation; it is not independent field evidence"),
                "evidence_ids": list(self._mechanism.evidence_ids),
                "failure_conditions": failure_conditions,
            })
        self.memory.put_evidence(reasoning)
        if reasoning.id not in self._mechanism.evidence_ids:
            self._mechanism.evidence_ids.append(reasoning.id)
        inconsistency = self._consistency.penalty()
        best = self._final_model
        xh = self._matrix(holdout)
        variables = {k: xh[:, i] for i, k in enumerate(self.domain.inputs)}
        pred = best.predict(variables)
        sd = best.predictive_std(variables)
        calibration = gaussian_calibration_report(holdout[out], pred, sd)
        uncertainty_error = calibration.ece
        p = np.clip(self._posterior, 1e-12, None)
        entropy = float(-np.sum(p * np.log(p)))
        exploration_error = float(entropy / np.log(len(p))) if len(p) > 1 else 0.0
        complexity = self._mechanism.complexity() / 50.0
        support_sources = {"simulation", "intervention"}
        if self._cross_domain_transfer is not None:
            support_sources.add("transfer")
        terms = ObjectiveTerms(
            complexity, prediction_error, causal_error, self._transfer_error,
            intervention_error, inconsistency, uncertainty_error,
            exploration_error,
            explanatory_depth_from_sources(self._mechanism, support_sources))
        result = NIAObjective(self.weights).score(terms)
        self._calibration = calibration
        self._metacognition = self._metacognition_summary(holdout, sd)
        self._step("evaluate",
                   f"NIA* objective = {result.total:.4f}",
                   {"terms": terms.as_dict(),
                    "contributions": result.contributions,
                    "calibration": calibration.to_dict(),
                    "metacognition": self._metacognition})
        return result

    def _metacognition_summary(self, holdout: dict[str, np.ndarray], sd: np.ndarray) -> dict[str, Any]:
        assert self._train is not None
        detector = NoveltyDetector(0.01).fit(self._matrix(self._train))
        pvals = detector.p_value(self._matrix(holdout))
        threshold = float(np.median(sd) * 2.0 + 1e-12)
        statuses = []
        for pv, s in zip(pvals, sd):
            if pv < 0.01:
                statuses.append("unknown")
            elif s > threshold:
                statuses.append("uncertain")
            else:
                statuses.append("known")
        return {"novel_fraction": float(np.mean(pvals < 0.01)),
                "status_counts": {s: statuses.count(s) for s in ("known", "uncertain", "unknown")},
                "epistemic_threshold": threshold,
                "mean_predictive_std": float(np.mean(sd))}

    # -- orchestration -------------------------------------------------------
    @property
    def consistency(self) -> ConsistencyReport:
        """Current consistency report from the last update stage."""
        return self._consistency

    def _promote_understanding(self) -> None:
        """Apply the eight-step gate and promote only an understood mechanism."""
        from ..metacognition.understanding_assessment import UnderstandingGate

        assert self._mechanism is not None and self._posterior is not None
        salience = 1.0 + float(np.max(self._posterior))
        self.memory.put_mechanism(
            self._mechanism, tier=3, salience=salience,
            provenance=self.domain.name)
        assessment = UnderstandingGate(self.memory).assess(self._mechanism)
        promoted = self.memory.promote_supported(min_evidence=1)
        self._understanding = assessment.to_dict()
        self._understanding["promoted"] = promoted
        self._step(
            "understanding",
            f"status={assessment.status}; missing={list(assessment.missing)}; "
            f"promoted={promoted}",
            self._understanding)

    def run(self) -> ResearchResult:
        if self._steps:
            raise RuntimeError(
                "ResearchLoop.run() is single-use; create a new loop for a new run")
        self.observe()
        self.analyze()
        self.hypothesize()
        self.test_invariance()
        self.plan()
        self.verify()
        self.critique()
        self.update()
        self.generalize()
        objective = self.evaluate()
        self._promote_understanding()
        question = ResearchAgenda(self.network, self._consistency).next_question()
        self._next_question = None if question is None else question.to_dict()
        assert self._mechanism is not None
        assert self._posterior is not None
        assert self._calibration is not None
        assert self._metacognition is not None
        assert self._falsification is not None
        assert self._shared is not None
        return ResearchResult(
            domain=self.domain.name,
            steps=list(self._steps),
            discovered_mechanism=self._mechanism,
            hypotheses=[{"expression": str(m.expr), "parameter": m.param_value,
                         "r2": m.r2, "bic": m.bic} for m in self._models],
            posterior=[float(x) for x in self._posterior],
            objective=objective,
            calibration=self._calibration.to_dict(),
            metacognition=self._metacognition,
            falsification=self._falsification.to_dict(),
            shared_structure={"score": self._shared.score,
                              "forms": sorted(self._shared.common_law_forms),
                              "explanation": self._shared.explanation},
            unification=self._unification,
            cross_domain_transfer=self._cross_domain_transfer,
            understanding=self._understanding,
            next_question=self._next_question)

    def run_next(self, adapter: ExperimentAdapter | None = None
                 ) -> ResearchOutcome | None:
        """Execute the agenda's next question, then recompute the agenda."""
        if self._next_question is None:
            return None
        if adapter is None:
            from ..data.adapters import SimulationAdapter
            adapter = SimulationAdapter(self.domain)
        executor = ResearchExecutor(self.network, self.memory, adapter,
                                    rng=self.rng)
        outcome = executor.execute(ResearchQuestion.from_dict(self._next_question))
        question = ResearchAgenda(self.network, self._consistency).next_question()
        self._next_question = None if question is None else question.to_dict()
        return outcome
