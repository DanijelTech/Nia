# AGENTS.md — repository knowledge for future sessions

This file is the persistent memory for work on NIA. Keep it factual: if a
change makes a statement here false, update this file in the same commit.

## What this repository is

NIA (Native Intelligence Architecture) is a mechanism-based, causal,
self-verifying reasoning engine. It is not an LLM. The core object is an
executable `Mechanism` (entities, relations, laws, causal edges, validity
conditions, predictions, evidence, uncertainty, limitations). The system
induces mechanisms from data, tests invariance across environments, actively
falsifies them, selects among hypotheses with the NIA* objective, stores them
in a four-tier memory, and links shared structure across domains.

## Primary direction (supreme law)

`docs/VISION.md` is the authoritative project direction.  The one-sentence law
is: **NIA does not memorise the world; NIA understands it.**  Data is evidence,
prediction is not proof of understanding, and benchmarks are measurement rather
than purpose.  Every change must serve mechanisms, causality, intervention,
counterfactuals, active falsification and a connected network of understanding.
If code, plan or benchmark disagree with `docs/VISION.md`, fix the code, plan or
benchmark — never the vision.

**Storage is not understanding.** Record counts, bytes and raw-data volume are
not success metrics. The evidence archive is an audit trail, not a data lake.
Phase 4 is mechanism compression and consolidation; W5/W6 storage and
performance migration activate only on a measured trigger (5 TB, concurrent
access, p95 budget). Never optimise storage capacity as a substitute for
explanatory compression.

## Setup and commands

```bash
pip install -e ".[test]"            # runtime + test/lint/type dependencies
python -m pytest -q                 # full test suite (incl. Hypothesis)
python -m pyflakes nia tests benchmarks
python -m mypy nia benchmarks       # strict via pyproject.toml
python -m nia --domain ideal_gas    # run the closed research loop
python -m nia --domain electrical --json
python -m nia --domain chemical_kinetics
python -m nia --domain darcy_flow
python -m nia --domain pendulum
python -m nia --domain ideal_gas --execute-next
python -m nia --dataset trees       # real-data vertical slice
python -m nia --dataset airfoil --json
python -m nia.supervise --allow-external --duration 7d  # long-running remote loop
python -m nia --continuous --verbose --allow-external --source-config deploy/sources.catalog.json
python -m nia.status --memory nia_memory.sqlite --journal nia_journal.sqlite
make install                         # venv + runtime dependencies
make run                             # foreground 7-day run
make status                          # systemd status and recent log
python -m benchmarks.run            # baseline JSON
python -m benchmarks.run --check    # compare functional metrics with baseline.json
python -m benchmarks.run --check-performance  # enforce p95 ceilings in budgets.json
python -m benchmarks.profile        # profiling report
python -m benchmarks.nia_bench      # 11-task NIA-Bench suite
python -m benchmarks.law_bench      # 5 reference-law tasks
python -m benchmarks.causal_bench   # 7 Phase 3 causal tasks
python -m benchmarks.reproduce --check   # functional reproducibility
python -m benchmarks.release_check --full  # all release gates
python -m benchmarks.release_check --static-only
python -m benchmarks.evolution_bench       # two-level mechanism evolution
python -m benchmarks.external_bench        # independent real-data evaluation
python -m benchmarks.external_bench --check  # compare with committed thresholds
python -m benchmarks.experiment_bench      # structural vs random design
python -m benchmarks.multilevel_bench      # coarse-grain, invariants, explanation
python -m benchmarks.observation_bench     # grounded observation broker
python -m benchmarks.competence_bench      # competence and representation change
python -m benchmarks.understanding_bench   # understanding vs prediction
python -m nia --continuous --verbose --journal nia_journal.sqlite
python -m nia --status --memory nia_memory.sqlite --journal nia_journal.sqlite
python -m nia --explain P --memory nia_memory.sqlite --at T=300 --at V=1
python -m nia.web --seed https://example.org/ --max-pages 5 --max-depth 1
python -m nia --enter-domain "phase transitions" \
  --seed https://en.wikipedia.org/wiki/Phase_transition \
  --mode domain-only --continuous
python -m nia --resume-domain phase_transitions_2026-12-05 --continuous
python -m nia --domain-status phase_transitions_2026-12-05
pip install -e ".[browser]"
python -m nia --enter-domain "phase transitions" --browser chrome \
  --mode domain-only --max-pages 20 --max-depth 1
```

Python 3.11+ is required (uses `X | None` type syntax and modern dataclasses).
CI runs pytest, pyflakes and mypy on Python 3.11, 3.12 and 3.13.

## Layout

- `nia/expression.py` — serialisable expression trees (the only representation
  of laws; never persist Python callables).
- `nia/uncertainty.py` — `Gaussian`, `Empirical`, credible intervals.
- `nia/numerics/` — `linalg.py` (safe solve, PSD, Mahalanobis) and `stats.py`
  (covariance, partial correlation, Fisher-z).
- `nia/core/` — `Evidence` (with shared source classification),
  `Mechanism` (including `abstraction_level`, `derived_from`,
  `explain_from_deeper_principles`, `generate_falsifying_conditions`),
  `Law`, `Prediction`, `MechanismNetwork` (`build_hierarchy`,
  `detect_inconsistencies_across_levels`, `compress_for_understanding`,
  `register_principle`), `compression.py` (`Mechanism.compressed`,
  `MechanismNetwork.compress`) and `unification.py` (`SharedPrinciple`,
  `MechanismNetwork.unify`, role-based cross-domain transfer).
- `nia/causal/` — `CausalGraph` (d-separation, backdoor sets),
  `LinearGaussianSCM` (exact linear do/counterfactuals), `NonlinearSCM`
  (additive-noise nonlinear do/counterfactuals), `InvertibleSCM`
  (non-additive `X = f(parents, U)`, exact/MCMC abduction and latent-confounder
  sensitivity in `invertible.py`), identification helpers and `pc_algorithm`.
- `nia/evolution/` — mechanism genome, variation operators, bounded
  quality-diversity archive, selection, lineage and the evolution engine.
- `nia/experiment/` — structural EIG over mechanism hypotheses, sequential
  discrimination and active validity-boundary search.
- `nia/discovery/` — `invariant_causal_prediction`, `symbolic_regression`,
  `refit_symbolic_model`, `classify_form`, multi-parameter `parametric.py`
  (including the integer-order mass-action grammar `fit_mass_action`),
  qualitative sign induction `qualitative.py`, dimensional analysis `units.py`
  and SINDy `sindy.py` (central differences or robust
  `local_polynomial_derivative`).  `nia/core/invariants.py` additionally
  discovers polynomial invariants.
- `nia/models/` — `BayesianLinearRegression`, `ODEModel`.
- `nia/exploration/` — `HypothesisSet`, expected information gain, design.
- `nia/metacognition/` — calibration, split/weighted conformal prediction
  (`conformal.py` adds covariate-shift weights, mechanism-level intervals and
  explicit epistemic/aleatoric variance decomposition), novelty, conflict,
  `understanding_assessment.py` (support signals, explanatory depth and the
  mandatory eight-step `UnderstandingGate`), `self_model.py` (known gaps),
  `unknown_detector.py` and the read-only `growth.py` understanding snapshot.
- `nia/consistency/` — claim and prediction agreement checks.
- `nia/logging/` — `VerboseJournal` with a human log and a JSONL sidecar for
  every research step.
- `nia/memory/` — SQLite four-tier store with bounded forgetting
  (`summarize_and_forget`, `ForgettingPolicy`, `ForgettingReport`) and
  understanding-aware promotion.
- `nia/optimize/` — NIA* objective and component metrics.
- `nia/research/` — falsification (including structural falsification),
  the closed research loop, the deterministic `agenda.py` that chooses the
  next research question (repair, evidence, prediction, uncertainty, conflict,
  shared structure, deepening, principle seeking, cross-domain unification and
  metacognitive gaps), `execution.py` that executes prediction tests, evidence
  gathering with novelty coverage, prediction derivation, shared-structure
  checks, deepening from lower-level mechanisms, principle registration,
  cross-domain unification with transfer, metacognitive-gap remedies,
  uncertainty reduction by refitting and model repair by refitting, `autonomy.py` (journal, checkpoints, approval gate, kill
  switch), `scheduler.py` (persistent priority queue and crash recovery),
  `remote.py` (resolve a mechanism to its allowlisted source),
  `supervisor.py` (bounded long-running cycles, restart and MTTR) and
  `continuous.py` (continuous orchestration with verbose journals and
  metacognitive assessment hooks).
- `nia/supervise.py` — CLI for the long-running supervisor with explicit
  `--allow-external`, `--duration` (`1h`…`7d`), rotating logs, SIGTERM/SIGINT
  handling, a stop file and a 7-day default horizon.
- `nia/run_continuous.py` — `python -m nia --continuous` entry point; forwards
  to the supervisor with `--verbose`/`--verbose-log` and always clears a stale
  stop file.
- `nia/status.py` — read-only CLI that prints mechanisms, evidence, prediction
  outcomes and mean parameter uncertainty from a memory/journal pair.
- `deploy/` — production install (`install.sh`), systemd unit and wrapper
  (`nia-supervisor.service`, `run-supervisor.sh`), start/stop/status scripts,
  an optional logrotate policy, a source-manifest example
  (`sources.example.json`) and the cross-domain source catalog
  (`sources.catalog.json`).
- `Dockerfile`, `docker-compose.yml`, `Makefile` — container and local
  production entry points.
- `docs/PRODUCTION.md` — all installation, run, monitoring and recovery
  commands; `docs/SOURCES.md` — source catalog and how to add a domain;
  `docs/REPRODUCIBILITY.md`, `docs/RELEASE_CHECKLIST.md` and
  `docs/RELEASE_NOTES_v1.0.md` — release evidence and process.
- `SECURITY.md`, `GOVERNANCE.md`, `CHANGELOG.md`, `CITATION.cff` — trust model,
  decision process, release history and citation metadata.
- `nia/resources.py` — executable 32 GB RAM / 5 TB disk / 4 GB VRAM budgets
  plus per-branch `BranchLimit` ceilings.
- `nia/domains/` — reference domains (`ideal_gas`, `electrical`,
  `chemical_kinetics` bimolecular mass action, `darcy_flow` groundwater flow,
  `pendulum`).
- `nia/observation/` — bounded observation of allowlisted structured sources:
  `ObservationSource` (licence, citation, SHA-256, time), `ObservationPipeline`
  (bounded evidence, mechanism tests, induction/falsification, questions),
  `ObservationBatch` (per-source error isolation).
- `nia/web/` — open-world observation (robots, pacing, SSRF, byte limits),
  structured extraction and claims; `prose.py` is a deterministic numeric-prose
  sensor that emits candidate claims only.  It never executes page content and
  never installs a mechanism.
- `nia/data/` — dataset schema/units, CSV/whitespace/Parquet/Arrow readers
  with `CsvLayout`, bounded remote acquisition (`remote.py`), explicit JSON
  record extraction (`json_records.py`), allowlisted source registry with JSON
  manifests and multi-target retargeting (`sources.py`), remote bootstrap
  (`bootstrap.py`), cross-source transfer
  (`crosscheck.py`), SQLite registry, leakage checks, experiment adapters and
  the data-only research pipeline; bundled real data lives in
  `nia/data/files/`.
- `benchmarks/run.py` — deterministic baseline harness; `benchmarks/baseline.json`
  is the committed baseline artefact; `--check` compares functional metrics
  against it and fails on drift.  `benchmarks/budgets.json` holds an explicit
  p95 ceiling per workload; `--check-performance` fails when one is crossed.
- `benchmarks/profile.py` — cProfile harness; `benchmarks/PROFILING.md` is the
  committed profiling artefact.
- `benchmarks/reproduce.py` — reruns the deterministic benchmarks in temporary
  files, records environment and functional digests, and writes
  `benchmarks/reproducibility.json`.
- `benchmarks/release_check.py` — version, placeholder, document, benchmark,
  reproducibility, test, lint and type release gates; writes
  `benchmarks/release_report.json`.
- `benchmarks/nia_bench.py` — 11-task NIA-Bench suite;
  `benchmarks/nia_bench.json` is the committed result artefact.
- `benchmarks/law_bench.py` — five reference-law tasks;
  `benchmarks/law_bench.json` is the committed result artefact.
- `benchmarks/causal_bench.py` — eight Phase 3 causal tasks;
  `benchmarks/causal_bench.json` is the committed result artefact.
- `benchmarks/external_bench.py` — independent evaluation on the bundled real
  measurements against constant and OLS baselines; `external_baseline.json`
  holds the committed thresholds and the gate is part of `release_check`.
- `docs/VISION.md` — the supreme vision and direction of the project.
- `docs/ARCHITECTURE.md` — vision-to-code map and formal definitions.
- `docs/DEVELOPMENT_PLAN.md` — phased development plan (phases 0–8,
  milestones, backlog, risks, first sprint).
- `docs/adr/` — architecture decision records (`ADR-0001-baseline.md`,
  `ADR-0002-real-datasets.md`, `ADR-0003-nonlinear-scm.md`,
  `ADR-0006-autonomy-safety.md`, `ADR-0009-nonadditive-scm.md`,
  `ADR-0012-epistemic-grammar-and-evaluation.md`).
- `.github/workflows/ci.yml` — Python 3.11–3.13 CI for pytest, pyflakes,
  mypy, NIA-Bench, the baseline drift check and the p95 performance check.
- `tests/` — one test module per layer, plus property, data, agenda,
  resource, compression, unification and autonomy tests.

## Non-negotiable invariants

0. **Vision supremacy.** `docs/VISION.md` is the law. No feature, benchmark or
   storage choice may turn NIA into a memorisation system, an LLM or a
   prediction-only model.
1. **No placeholders, stubs or simulated functionality.** Every public
   function must have real logic and a test. If a feature cannot be completed,
   do not add a fake version.
2. **Mechanisms must remain serialisable and executable.** Laws are `Expr`
   trees; parameters are `Distribution` objects. `Mechanism.to_dict()` followed
   by `Mechanism.from_dict()` must still predict.
3. **Ground truth is evaluation-only.** `TabularDomain._true()` and
   `ground_truth_mechanism()` may generate data and score/falsify, but the
   learner must never fit on them.
4. **No silent defaults in the objective.** `evaluate_model()` requires all
   inputs; do not add fallback zeros for missing terms.
5. **Validity conditions are mandatory for induced mechanisms.** Every
   discovered mechanism gets the domain bounds as validity conditions.
6. **Documentation must match code.** `README.md` and
   `docs/ARCHITECTURE.md` describe the actual modules and algorithms. Update
   them with any behavioural change.
7. **Uncertainty is explicit.** Do not return bare point estimates where a
   distribution or interval is available.
8. **Language allocation is measured, not guessed.** Follow the allocation
   matrix below; migrate a component only when a stated budget is missed.
9. **Quality gates stay green.** `pytest`, `pyflakes`, `mypy --strict` and the
   baseline benchmark must pass on Python 3.11–3.13 before a change is merged.
10. **Models are revisable.** `MechanismNetwork.replace()` versions a model and
    invalidates dependents; never silently overwrite a mechanism.
11. **Semantic consistency is mandatory where units are declared.** A law with a
    `unit_map` must pass `check_mechanism_units`.
12. **The next research question is explicit.** `ResearchAgenda` must be able
    to name the next repair, evidence, prediction, uncertainty, conflict or
    analogy question from the network.
13. **Storage is not understanding.** Record counts, bytes and raw-data volume
    are not success metrics. The evidence archive is an audit trail, not a
    data lake; storage and performance migration are trigger-based.
14. **Independent evaluation is held out.** External benchmark thresholds are
    measured on held-out real data. Never tune on the test split, and never
    hide a known grammar failure behind a favourable aggregate.
15. **Prose is a sensor, not knowledge.** A prose claim is a candidate. No
    prose reader may install a mechanism, execute page content or be treated
    as a reasoning core.
16. **Understanding is gated by eight steps.** Prediction, calibration and a
    good fit are never sufficient. A mechanism is `understood` only when the
    `UnderstandingGate` records hypothesis, mechanism, explanation, novel
    prediction, independent test, alternatives, reasoning audit and a
    non-refuted epistemic status. Otherwise it stays `not_understood` or
    `refuted`. Promotion to specialised/core memory requires the gate.

## Conventions

- Use type hints and `@dataclass` where natural. `mypy --strict` must pass.
- Core runtime dependencies are limited to NumPy and SciPy; tests use pytest
  and Hypothesis. Parquet/Arrow support is the optional `data` extra
  (`pyarrow`), never a hidden import.
- Documentation language: user-facing `README.md` is Slovenian; code, tests,
  `AGENTS.md` and `docs/ARCHITECTURE.md` are English.
- Keep functions focused; prefer explicit control flow over cleverness.
- Comments explain non-obvious invariants only; do not narrate the diff.
- New public API must be exported from the relevant `__init__.py` and covered
  by a test.

## Language and runtime allocation

Python is the orchestration and semantic layer, not a universal runtime.
Assign the right language/runtime to each operational function, and change it
only when a measured trigger is crossed. The current implementation is pure
Python + NumPy/SciPy; the table records the intended allocation and migration
triggers.

### Allocation matrix

| Operational function | Current | Preferred at scale | Why / migration trigger |
| --- | --- | --- | --- |
| Mechanism model, evidence, causal graphs, hypotheses, research loop | Python | Python (orchestration) | Readability, auditability, ecosystem. Keep as the reference implementation. |
| Vectorised numerics (linear algebra, covariance, Gaussian conditioning, Mahalanobis) | NumPy/SciPy | NumPy/SciPy with BLAS/LAPACK | Already compiled. Vectorise before rewriting anything. |
| Symbolic expression evaluation and rewriting | Python | Numba or Rust | Profile first. Migrate when expression evaluation dominates CPU. |
| Symbolic regression search | Python | Rust/C++ or Numba | Search is combinatorial. Migrate when candidate scoring misses the latency budget. |
| Graph algorithms (d-separation, PC, backdoor search) | Python | Rust/igraph with compiled kernels | Migrate when graph size or latency exceeds the budget. |
| ODE integration and simulation | Python + NumPy | Julia (DifferentialEquations.jl) or Rust | Migrate for stiff/large systems or high-throughput simulation. |
| Constraint solving and experiment planning | Python (EIG) | Z3 / OR-Tools | Use a solver for combinatorial constraints; do not hand-roll one. |
| Probabilistic inference | NumPy/SciPy | PyMC/Stan/JAX | Migrate when models exceed conjugate/closed-form cases. |
| Dataset ingestion (CSV/whitespace/Parquet/Arrow) | Python stdlib + optional pyarrow | DuckDB/Arrow at scale | Migrate when row counts or parse latency exceed the Phase 4 budget. |
| Persistent memory and queries | SQLite | DuckDB/Parquet or PostgreSQL | Migrate at 5 TB scale or when concurrent access is required. |
| Evidence archive | SQLite | Parquet/Arrow + object storage | Columnar, compressed, append-only storage for large evidence sets. |
| CLI and API | Python | Python (argparse/FastAPI) | Fine at all scales. |
| Parallelism and long-running supervision | Python processes | Ray/Dask + Rust workers + container supervisor | Migrate when single-process runtime or fault isolation is insufficient. |
| GPU use (4 GB VRAM) | none | JAX/PyTorch/CUDA | Only for numeric kernels or surrogate models; never for an LLM core. |
| Testing and verification | pytest + Hypothesis + mypy strict | Same, plus differential tests per compiled kernel | Mandatory before any compiled kernel is accepted. |
| Formal invariants | tests | TLA+/Lean/Coq (optional) | Only for safety-critical invariants that tests cannot cover. |

### Decision rules

1. **Measure before migrating.** A language change requires a profile or
   benchmark showing that the current runtime misses a stated budget (latency,
   RAM, throughput, concurrency or fault tolerance).
2. **Keep Python as the reference implementation.** Every compiled kernel must
   have a Python oracle and differential/equivalence tests.
3. **Preserve serialisability and auditability.** No compiled component may
   hide state that the mechanism/evidence representation cannot express.
4. **Prefer libraries over rewrites.** NumPy/SciPy, Z3/OR-Tools, DuckDB and JAX
   come before a custom kernel.
5. **No LLM in the core.** GPU/ML runtimes may accelerate numeric kernels or
   surrogate models, never replace the mechanism/causal substrate.
6. **One owner per boundary.** FFI boundaries must be narrow, typed, versioned
   and covered by tests.
7. **Semantics changes are atomic.** If a compiled kernel changes semantics,
   the Python reference and the documentation change in the same commit.

### Current status

All core code is Python + NumPy/SciPy. There are no compiled kernels, no GPU
use and no external solver dependencies. The migration triggers above are not
yet met; this policy prevents premature rewrites while keeping the migration
path explicit.

The latency trigger is no longer prose: `benchmarks/budgets.json` commits a
p95 ceiling per workload (`max(1 s, 3 x reference p95)`) and
`python -m benchmarks.run --check-performance` fails when one is crossed.  CI
runs it together with the baseline check.  Crossing a ceiling is the measured
condition that opens the ADR-0005 review for compiled kernels.

Phase 0 quality gates are active: CI runs pytest, pyflakes and `mypy --strict`
on Python 3.11–3.13; Hypothesis property tests cover four core invariants; the
baseline benchmark and profiling artefacts live in `benchmarks/`.

NIA-Bench (`benchmarks/nia_bench.py`) runs prediction, causality,
intervention, calibration, transfer, exploration, real-data and law tasks; a
failing task exits non-zero.

Phase 2 adds multi-parameter parametric regression, dimensional analysis and
SINDy ODE discovery.  The five reference laws (ideal gas, Ohm, Kepler,
exponential decay, pendulum) are checked by `benchmarks/law_bench.py`.

Phase 3 adds additive-noise nonlinear SCMs, multi-start/importance-sampling
abduction, nonlinear counterfactuals, front-door and instrumental-variable
identification, and linear sensitivity bounds.  `benchmarks/causal_bench.py`
checks eight tasks with known ground truth, including the non-additive
invertible counterfactual.

Vision alignment additionally provides: mechanism revisions with dependent
invalidation (`MechanismNetwork.replace`), symbolic abstraction
(`MechanismNetwork.abstract`), expression-shape and dimensionless cross-domain
similarity, unit-aware semantic consistency, an explicit research agenda and
executor (`ResearchAgenda` + `ResearchExecutor`), an executable resource
governor, and an `understanding_pass_rate` in NIA-Bench so prediction and
calibration cannot dominate the score.  Every NIA-Bench task must declare its
category explicitly (keyword-only `category`); `measurement` tasks never enter
`understanding_pass_rate`, and a missing or unknown category raises.

Phase 4/6 increments additionally provide: explicit `abstraction_level` and
`derived_from` metadata with `build_hierarchy()` and
`detect_inconsistencies_across_levels()`; measured qualitative behaviour in
cross-domain similarity; `compress_for_understanding()`; executable
`generate_falsifying_conditions()`; a prediction-only penalty in the agenda and
`deepen_mechanism`, `seek_deeper_principle`, `cross_domain_unification` and
`metacognitive_gap` questions with real executor handlers; a shared-principle
registry; novelty coverage from `UnknownDetector`; explanatory depth in NIA*
with a prediction discount; understanding-aware promotion and
`summarize_and_forget()`; per-branch `BranchLimit`; and `ContinuousResearcher`
as the production continuous path with per-step metacognition, next-question
logging and bounded journals.  Phase 7.5 adds qualitative mechanisms and
downward specialization: `QualitativeRelation` signs with falsifying probes,
qualitative induction and holdout sign tests, `quantify_mechanism` to refit a
quantitative law, and `MechanismNetwork.specialize` to install a target-domain
mechanism from a shared principle.  Phase 8 adds the 1.0.0 release:
`SECURITY.md`, `GOVERNANCE.md`, `CHANGELOG.md`, release notes, ADR-0007 and
ADR-0008, `benchmarks/reproduce.py`, `benchmarks/release_check.py`,
reproducibility/release artefacts and tag-triggered CI.  Phase 9 adds the
first mechanism-evolution increment (`nia/evolution/`, guided composition,
quality-diversity archive, lineage and `benchmarks/evolution_bench.py`).  The
suite has 561 tests.  The observation layer adds `nia/observation/`: allowlisted
observations are reduced to bounded evidence,
tested against existing mechanisms or induced/falsified through
`DataResearchPipeline`; a failed induction is stored as an `observation_gap`
and reported by `SelfModel`.  Raw data is never archived as knowledge.

Phase 3.7 extends the causal, epistemic, grammatical and evaluation layers:
`nia/causal/invertible.py` adds non-additive invertible SCMs, exact and MCMC
abduction with ESS and latent-confounder sensitivity; `nia/metacognition/
conformal.py` adds covariate-shift weighted conformal, mechanism-level
intervals and explicit epistemic/aleatoric decomposition; the discovery
grammar adds integer-order mass action, polynomial invariants and robust
local-polynomial SINDy derivatives; `nia/domains/chemistry.py` adds a
bimolecular mass-action reference domain; the agenda adds
`probe_validity_boundary`, `resolve_level_conflict` and `merge_mechanisms`;
`Mechanism.diff`/`merge` and `MemoryStore.propagate_confidence` add the
mechanism lifecycle; `benchmarks/external_bench.py` adds independent
real-data evaluation; and `nia/web/prose.py` adds a deterministic prose
sensor that only emits candidate claims.

Phase 3.8 adds the mandatory eight-step `UnderstandingGate`: compared
hypotheses, mechanism, explanation, novel prediction, independent test,
compared alternatives, reasoning audit and a non-refuted epistemic status.
The gate is adversarial: it rejects circular confirmation, apparent
interventions, merely formal alternatives, empty reasoning traces and
same-source transfer.  A synthetic simulation is not independent evidence, so
the ideal-gas loop remains `not_understood`; the research loop records the
evidence and promotes only after `evaluate()` when the gate passes.  The status
and supervisor report `understood` / `not_understood` / `refuted` per
mechanism.  `support_score` is explicitly not understanding.  See ADR-0013.

Phase 1 provides the real-data vertical slice in `nia/data/`: validated
schemas with units, CSV/whitespace/Parquet/Arrow readers, a SQLite dataset
registry, leakage checks, experiment adapters and a data-only pipeline.  The
bundled `trees` dataset yields `Volume ≈ a · Girth²`; `airfoil` is kept as a
harder dataset where the simple grammar honestly fails the tolerance.

## Gotchas

- `Mechanism.predict()` evaluates only `kind="algebraic"` laws, in dependency
  order. Differential laws are executed by `ODEModel`.
- `Mechanism._run_laws()` accepts temporary parameter overrides; use it for
  finite-difference sensitivity instead of mutating `Law.params`.
- Symbolic regression chooses `SymbolicModel.param_name` so it cannot collide
  with an input variable. Never hardcode `"a"` when evaluating or refitting a
  model; use `model.param_name`.
- `LinearGaussianSCM.counterfactual_distribution` zeroes the abducted exogenous
  noise of every intervened variable. Without this, `do(X_k = v)` would return
  `v + U_k` whenever the evidence informs `U_k`.
- `MechanismNetwork.compose` merges all twelve mechanism parts. Duplicate law
  outputs, conflicting initial/boundary conditions and conflicting entity
  definitions raise instead of being silently dropped.
- `ResearchLoop.run()` is single-use; create a new loop for another run.
- The research loop checks consistency both through parameter claims and through
  prediction agreement, so a parameter-free law is not vacuously consistent.
- `ODEModel.fit` keeps the full joint parameter covariance; trajectory
  uncertainty samples it jointly. Do not discard off-diagonal covariance.
- `Empirical` treats a 1-D array as `n` scalar samples and rejects weights that
  do not match the sample count or are negative / all zero.
- The real-data pipeline has no ground truth. It reports causal, transfer,
  intervention and cross-mechanism terms as unavailable; do not fill them with
  zeros.
- Real-data holdout falsification uses `error_scale=std(target)` (normalized
  absolute error), not a per-row relative ratio.  Synthetic domains keep the
  original relative-error path.
- Small cross-sectional datasets use `Dataset.stratified_indices()` (fold 0
  test, fold 1 validation, rest train) so each split spans the full range.
- `nia/data/files/` contains bundled real measurements with their source and
  citation in `README.md`; never replace them with synthetic data.
- `nia.data.remote` has no default host: constructing `RemotePolicy` without an
  explicit `allowed_hosts` set raises.  It rejects non-https schemes,
  credentials, fragments, non-default ports, redirects, oversized bodies and
  unknown content types.  A fetch is evidence with a SHA-256 snapshot, not a
  licence to archive raw data; do not add a crawler or a default allowlist.
- `CsvLayout.header_marker` names the last metadata line (NASA POWER uses
  `-END HEADER-`); `header_prefix` finds the header itself (Open-Meteo, USGS);
  `column_patterns` and `keep_columns` select numeric columns from RDB files;
  `missing_values` sentinels such as `-999` are rejected, never parsed.
  `SourceRegistry` derives its allowlist from `RemoteSource` declarations and
  refuses a source without a licence or citation.
- `CsvLayout.skip_missing_rows=True` drops rows with a declared missing
  sentinel and records `dropped_rows`/`total_rows` in `Dataset.metadata`; it is
  never silent.  `DataResearchPipeline.correlation_threshold` is explicit;
  relax it only for a documented physical relation (the USGS rating curve uses
  0.9999), never to hide target leakage.
- `RemoteDatasetAdapter` is lazy and external: the approval gate runs before
  `observe` performs the fetch.  `RemoteSourceResolver` matches a mechanism to
  a source by covering its inputs and target; it never gathers evidence from an
  unrelated schema.  `refresh_all()` invalidates snapshots for the next cycle.
- `retarget_sources` derives one schema per measured target; the CLI default
  `--multi-target` bootstraps every measured column, so one source can yield
  many mechanisms.  A target whose only admissible model is constant raises
  "symbolic regression found only constant models"; it is never turned into a
  fake mechanism.  `--single-target` restores one target per source.
- `--source-config` loads `RemoteSource` declarations from a JSON manifest;
  the manifest is data, not engine code.  `deploy/sources.catalog.json` spans
  astronomy, climate, society, economics, demography and biology.  Derived
  sources are added to the registry so the resolver can gather evidence for
  every target.  JSON sources use `json_layout` with explicit `record_path` and
  `field_map` (dot paths and list indices); `nia/data/json_records.py` parses
  them and `fetch_dataset` dispatches before suffix detection.  The manifest
  rejects a JSON source without a field map rather than guessing its shape.
- `ResearchAgenda` requests fresh evidence only after
  `evidence_max_age_seconds`; the question carries a stable `stale_bucket`, not
  a per-call timestamp, so the scheduler does not enqueue endless duplicates.
- The supervisor needs a bound (`max_cycles` or `max_seconds`).  It records
  errors, continues, logs every cycle, and reports MTTR from the failure to the
  next successful cycle.  A 7-day run is `--duration 7d`; a stop file or SIGTERM
  ends it cleanly after the current cycle.
- `deploy/run-supervisor.sh` adds `--no-bootstrap` when memory already holds
  mechanisms, so a systemd restart does not re-bootstrap every source.  The
  unit uses `Restart=on-failure`; a clean 7-day completion is not restarted.
- `--log-file` uses a rotating handler (10 MiB × 5 by default); do not combine
  it with the optional logrotate policy on the same file.
- `VerboseJournal` writes a human log and a `.jsonl` sidecar; every record has
  both a sentence and a structured payload.  The supervisor's `observer` hook
  must never stop research when logging fails; it logs the observer error and
  continues.
- `ContinuousResearcher` wraps `Supervisor`; it does not duplicate cycle,
  restart or MTTR logic.  `--continuous` strips its own flag and forwards to
  `nia.supervise`, which still requires explicit `--allow-external`.
- `--duration` accepts `m`, `h` and `d` (`30m`, `1h`, `6h`, `1d`, `7d`);
  `--days` is the legacy alternative.  The supervisor logs every scheduler
  step, then a read-only `understanding:` snapshot; `nia.status` prints the
  aggregate, each mechanism's law/parameters/validity/evidence/predictions and
  the newest journal events (`--events`, default 50).  Neither is a progress
  score; falsification remains the gate.  `--log-level DEBUG` adds each step's
  rationale and full outcome.
- Open-world web observation is allowed through `nia/web/` (ADR-0010): arbitrary
  public HTTPS URLs, no source allowlist, but robots.txt, request pacing, SSRF
  rejection, content-type/size limits and no credentials.  Do not add headless
  login, paywall/CAPTCHA bypass or raw-page archiving.  Web claims are
  candidates, never truth; a prose reader may be a non-core sensor only.
- NIA-Bench thresholds are part of the contract. Do not loosen a threshold to
  hide a regression; change it only with a documented measurement reason.
- Every NIA-Bench `TaskResult` must declare `category` explicitly
  (`measurement` or `understanding`); there is no default.  A measurement task
  can never enter `understanding_pass_rate`, and a task with a missing or
  unknown category raises instead of being silently counted as understanding.
- `benchmarks/budgets.json` is the numeric form of the latency trigger, not an
  SLO.  A workload without a budget is a contract violation.  Do not raise a
  ceiling to hide a regression; crossing one opens the ADR-0005 review.
- `nia.discovery.parametric` searches a bounded template library, not an
  arbitrary expression space.  Add a template only with a test and a stated
  physical motivation.
- `nia.discovery.units` treats numeric constants as dimensionless; parameter
  units must be supplied explicitly.  Do not weaken the dimensional checks to
  make an inconsistent law pass.
- `nia.discovery.sindy` uses central-difference derivatives and the selected
  library.  Validate discovered ODEs by independent simulation; do not treat a
  low STLSQ residual as proof of the true ODE.
- `MechanismNetwork.replace()` keeps the same id, increments `revision`, archives
  the old model and invalidates dependents.  The replacement itself stays
  `active`; invalidating it would silently destroy the correction.  Do not
  mutate a mechanism in place to pretend a correction happened.
- `MechanismNetwork.compose` merges unit maps and rejects conflicting units for
  the same symbol.  A composite must not silently lose the dimensional
  semantics of its parts.  `add()` and `replace()` reject a mechanism whose
  declared unit map is incomplete or dimensionally inconsistent.
- `Mechanism.validate()` checks that every law expression uses only its
  declared inputs and parameters, and rejects duplicate entity names.  A
  malformed law must not survive as an executable mechanism.
- `Law` requires exactly one expression per output and scalar parameter
  distributions; `Mechanism.validate()` also rejects declared-but-unused
  parameters.  Do not hide a dead parameter in a law.
- `LinearGaussianSCM` requires an explicit weight for every edge and an
  explicit `noise_sd` for every node; missing values raise instead of silently
  becoming 1.0.  Zero intercepts remain the canonical default.
- `collect_claims` keys parameters by their fully qualified `law.parameter`
  name unless a canonical map overrides it.  Two laws may both call a
  parameter `p0` without being treated as the same quantity.
- `ODEModel.simulate()` and `ODEModel.fit()` reject `substeps < 1`.
- `ResearchLoop.analyze()` stores the candidate parent set and
  `hypothesize()` fits only those predictors.  `_build_mechanism()` derives law
  inputs and causal edges from the expression's actual variables, never from
  every declared domain input.
- `ResearchExecutor` persists mechanism mutations (evidence, predictions,
  repairs) back to memory and allocates collision-free evidence ids.  Do not
  mutate the network object without writing it back.
- `ResearchExecutor` executes `reduce_uncertainty` as a refit from fresh
  observations, because collecting rows alone does not change a stored
  posterior.  Repair and uncertainty reduction require an adapter with
  `can_intervene`; a historical table cannot supply fresh experiments.
- `NonlinearSCM.do` removes all incoming edges of an intervened node; keeping
  them would leave a mutilated graph that still claims the parents influence a
  fixed quantity.
- `ODEModel.fit` raises when the optimizer fails or returns non-finite values;
  a silent bad fit is not a mechanism.
- `NoveltyDetector.fit` handles one-dimensional inputs by keeping the
  covariance two-dimensional.
- `mechanism_intervention_error` normalises a deterministic interventional
  outcome by its magnitude, not by an artificial epsilon; otherwise the NIA*
  intervention term explodes when the true outcome has zero variance.
- `Mechanism.compressed()` removes a parameter only when its 95% credible
  interval contains a neutral value (1 for multiplication/power, 0 for
  addition), the parameter is used only in that neutral role, the candidate is
  smaller, and its predictions agree on a design grid from the validity
  conditions.  `MechanismNetwork.compress()` versions the result; a failed
  attempt leaves the network unchanged.
- Compression is model compression for understanding, not data compression or
  storage scaling.  Do not use it to justify a larger evidence archive.
- `MechanismNetwork.unify()` requires a common form, shape and a common motif or
  dimensionless signature, plus an exact expression-tree alignment; surface
  similarity is not enough.  `SharedPrinciple.transfer()` refits only free
  constants and must beat the constant baseline to count as transferred.
- A role principle is tied to the target law's declared inputs and parameters;
  extra or unaligned symbols make unification fail instead of guessing.
- `MechanismNetwork.abstract()` resolves producing laws and eliminates internal
  variables.  Use it to expose an interface, not to hide a copy of the model.
- `law_dimensionless_groups()` ignores single-symbol trivial invariants; the
  role-level signature compares output/input exponent patterns, so a ratio law
  and a product law remain distinguishable.
- `Mechanism.unit_map` is optional, but once declared it must cover every law
  input, output and parameter; incomplete maps are reported, not ignored.
- `ResearchAgenda` is deterministic and rule-based; it must not be replaced by
  an opaque score or an LLM.
- `ResearchExecutor` must return `blocked` when it lacks an adapter, a
  candidate model or a conflict resolution; never fabricate an experiment.
- Repair refits the mechanism from fresh observations, keeps the id, creates a
  new revision and invalidates dependents.  It must not silently mutate the old
  law in place.
- `ResourceGovernor` defaults to the vision envelope; a smaller budget must be
  explicit in tests or callers.
- `NonlinearSCM` assumes additive independent Gaussian noise.  Abduction uses
  importance sampling and reports ESS; a low ESS must raise, not be hidden.
- Counterfactual prediction must zero the noise of intervened nodes, otherwise
  `do(X=v)` returns `v + U`.
- Front-door and IV checks are graphical criteria; the linear estimators and
  `linear_omitted_bias_bounds` are diagnostic and must be labelled as linear.
- `CausalGraph.is_valid_adjustment` removes edges **out of** the cause before
  d-separation. This is the backdoor criterion, not the front-door criterion.
- `pc_algorithm` returns a `PDAG`. Undirected edges are genuine ambiguity; do
  not fabricate a direction.
- ICP uses a robust residual-variance ratio guard (`max/min ≤ 25`). Bartlett's
  test is intentionally not used because it over-rejects near-zero variances.
- The research loop's `analyze` step uses log-linear ICP when all quantities
  are positive, and falls back to PC associations when ICP is inconclusive.
  This fallback is reported in the step summary and must stay honest.
- Memory `deduplicate()` links the kept item to the removed duplicate with a
  `supersedes` link and calls `remove(..., keep_links=True)` so provenance is
  not lost.
- `MemoryStore.search()` updates `last_access` and `access_count` for the
  returned items; `get()` does not.
- `Evidence.summarized()` and `Dataset.to_evidence(max_rows=32)` bound the
  evidence archive to a small sample plus full summary statistics and the
  original row count.  Do not store full raw datasets in the archive; it is an
  audit trail, not a data lake.
- `ResearchJournal` records approvals, task outcomes and resource stops, and
  checkpoints completed task ids.  `AutonomousResearcher` skips completed
  tasks on resume; blocked tasks are not completed and may be retried.
- `DenyExternalActions` is the default approval policy.  External adapters
  require explicit `allow_external=True` or a custom `ApprovalPolicy`; never
  auto-approve a real experiment.
- `FileStopSwitch` and `max_steps`/`max_seconds` bound every autonomous
  session.  The resource governor is checked before each step.
- `task_id_for_question()` must stay deterministic; changing its inputs changes
  checkpoint identity and can re-run completed work.
- `ResearchScheduler` persists a priority queue in the journal.  A task left
  `started` after a crash is requeued only if it is internal; an interrupted
  external action moves to `needs_review` and requires `resolve_review()`.
- Stale queued questions are cancelled when they no longer appear in the
  agenda.  Do not execute a stale research question just because it is queued.
- `ResearchScheduler.run()` checkpoints queue state after every step; do not
  bypass the journal when adding or completing tasks.

- `Mechanism.abstraction_level` and `derived_from` are explicit metadata.
  A mechanism with parents must have `abstraction_level >= 1`; `validate()`
  rejects self-reference, duplicates and a derived mechanism whose level was
  not raised. `compose()` sets level `max(parts)+1` and `derived_from` to the
  parts; `abstract()` sets level `source+1`; compression and repair preserve
  both. `build_hierarchy()` raises on an unknown/inactive parent, a cycle or a
  child that is not strictly above its parent. Do not auto-invent parent links.
- `qualitative_behaviors()` measures monotone behaviour only when every input
  of an algebraic law has an explicit range or positive condition. When it is
  unmeasured, `SharedStructure.qualitative_measured` is false and the score
  uses the older signal weights; never fabricate a validity box to force a
  qualitative match. `build_shared_principle()` rejects a pair whose measured
  qualitative signatures do not intersect.
- `generate_falsifying_conditions()` distinguishes `boundary` (prediction must
  be defined and finite), `outside_validity` (strict prediction must refuse),
  `parameter_instability` (point prediction must stay within tolerance at the
  two-sigma edge) and `inactive_causal_edge` (perturbing the source must move
  the target). Parameter instability means intervals must widen; it is not by
  itself a refutation. Boundary/outside/inactive-edge failures are structural.
- `compress_for_understanding()` removes a validity condition only when another
  condition implies it (the accepted region may not grow) and an entity only
  when no law, edge, relation, condition, initial/boundary condition or unit
  map references it. Every step must validate, reduce complexity and reproduce
  the design-grid predictions; causal edges are never removed.
- `MemoryStore.summarize_and_forget()` compacts only active mechanisms with a
  supported prediction and no refuted prediction or counter-evidence. It keeps
  evidence cited by a supported prediction and the newest evidence, writes a
  `summary_<mechanism>` item carrying the removed sources and row count,
  re-points provenance links to the summary and rewrites predictions to cite
  it. The global `max_evidence_items` cap may remove only unreferenced,
  non-summary evidence. VACUUM is intentional: forgetting must release pages.
- Promotion (`promote_supported`, `promote_to_core`) requires the eight-step
  `UnderstandingGate`, not just an evidence count. `require_support=False` and
  `require_understanding=False` are only for inspecting legacy stores; do not
  use them to promote a prediction-only model.
- `UnderstandingGate` returns `understood`, `not_understood` or `refuted`.
  `not_understood` is the honest "I do not understand" state, not an error.
  `support_score` is not understanding; `understanding_score` is only a
  compatibility alias for `support_score`.
- The research loop records hypothesis, verification-prediction, intervention,
  transfer and reasoning-trace evidence, then promotes only after `evaluate()`
  through the gate. Do not move promotion back into `update()` before the
  intervention and reasoning evidence exist.
- `audit_reasoning` records assumptions, steps and failure conditions. It does
  not make a mechanism understood; the gate still decides.
- `evaluate_model()` requires `support_sources` and computes explanatory depth
  from them. The default weights make causal/interventional/transfer/
  consistency terms heavier than prediction, and the prediction weight is
  discounted by depth. Do not add a fallback depth or a default support set.
- Evidence source classification is central in `core/evidence.py`:
  `synthetic:*` is simulation, `intervention:*` is intervention,
  `transfer:*` is transfer. A new provenance family must be added there, not
  duplicated in memory or metacognition.
- `ContinuousResearcher` is the production continuous path used by
  `nia.supervise`; it wraps `Supervisor` and must receive the remote
  `refresher`. Do not reintroduce a second observer that duplicates assessment,
  self-model, forgetting or next-question logging.
- `BranchLimit` is charged by `ResearchScheduler` before a question executes.
  An exhausted branch is marked blocked with the formal reason; call
  `release_branch()` only when a deliberate new budget is granted. Do not
  silently reset a branch inside the scheduler.
- `ResearchScheduler` cancels stale queued questions in one `queue_hygiene`
  step per cycle and caps *new* agenda enqueues at `max_steps` by default,
  scanning past blocked/duplicate questions so one blocked repair cannot
  starve the rest of the agenda. The agenda
  is the only source of queued research questions; observation findings are
  logged, not enqueued. Keep question `details` stable for a persistent state
  (for example `{"counter_evidence": True}`), otherwise a changing list creates
  a new task id every cycle.
- NASA POWER production defaults exclude delayed CERES solar products. Rows
  with `-999`/`-999.0` are dropped and counted in dataset metadata; if every
  row is missing, the source fails honestly instead of fabricating data.
- Remote hosts that are loopback, private, link-local, reserved or multicast
  are rejected unless `RemotePolicy(allow_private_hosts=True)` is explicit.
  Do not relax this to make a local test pass; use `HttpClientTransport`
  directly for a local test server.
- Functional reproducibility is enforced; wall-clock timings are not.  Never
  include timing keys in a functional digest or compare timings bitwise across
  machines.
- `benchmarks/release_check.py` is the release contract.  Do not tag a release
  while any gate fails, while `pyproject.toml` and `nia.__version__` disagree,
  or while a required release document is missing.
- The licence is GPL-3.0-only.  Keep `LICENSE`, `NOTICE`, `pyproject.toml` and
  ADR-0007 consistent; a licence change requires a new ADR and owner approval.
- `Mechanism.predict()` checks validity conditions against produced intermediate
  values as well as inputs and context.  Do not revert to input-only checks:
  composed mechanisms rely on intermediate validity being enforced.
- Evolution must stay bounded and revisioned: validate every child, keep the
  archive/lineage bounded, and never execute generated code.  The engine counts
  unique evaluations by structural fingerprint.
- `select_parent()` samples the tournament without replacement; with replacement
  a two-member tournament could repeatedly pick the same weak genome.
- `benchmarks.evolution_bench` is a controlled task (`z = sin(x²)` from
  `u = x²` and `z = sin(u)`); passing it does not prove open-ended evolution.
- `structural_information_gain()` is EIG over mechanisms, not parameters.  A
  point where two mechanisms agree must remain uninformative even if it is
  optimal for estimating a shared constant.
- `discriminate()` must never invent an observation.  An observational adapter
  with no row within two standard deviations yields no update; the result is
  `inconclusive`/`blocked`, not a fabricated winner.
- `search_validity_boundary()` reports points outside the declared box as
  refused.  Do not treat them as valid data points.
- `discriminate_mechanisms` requires the two mechanisms to share the exact
  external input set and an explicit range validity box.  Otherwise the
  executor blocks instead of extrapolating a box.
- `Invariant` and `Symmetry` are first-class mechanism fields; `validate()`
  checks their variables and duplicate ids.  `discover_linear_invariants()` is
  linear only and rejects trivial single-column constants.  Do not claim a
  nonlinear invariant from it.
- Coarse-graining fits a macro law on aggregated data.  It is not a proof of
  emergence; keep the limitation.  A mixed-unit group must leave `unit_map`
  empty rather than invent a unit.
- Contrastive contributions are one-at-a-time.  If their sum differs from the
  total change, report the interaction; do not present them as an exact
  decomposition.
- Counterfactual explanations are mechanism-level, not identified SCMs; label
  them accordingly.
- `ObservationBroker` never browses or scrapes.  It ranks only allowlisted
  structured sources; a source without licence, citation or allowed host is
  not evidence.  Retargeting is allowed only from a declared measured column.
- `ConceptGraph` is bounded and unit concepts are source-independent so graphs
  merge without conflict.  Do not turn it into an unbounded text knowledge
  base.
- `Claim` statuses are strict: metadata claims are `declared`, not
  `supported`; range/relation claims are tested against data.  A refuted claim
  is a schema/source conflict and may produce a `gather_evidence` question
  only when the target mechanism already exists in the network.
- `CompetenceModel` is a decision aid, not a proof.  Low effective samples or
  probability below 0.5 must recommend `explore`; do not turn it into a
  hard-coded operator ranking.
- `diagnose_representation` must not invent a law.  It proposes changes; the
  executor refits and compares quality.  If no refitted model beats the
  current quality, record a `representation_gap` and return `blocked`.
- `build_derived_data`/`rewrite_to_original` must keep the mechanism's external
  inputs unchanged; derived variables are internal to the fit, not a new
  public interface.
- A `representation_gap` is not the same as a refuted prediction: it says the
  current grammar is inadequate, not that a specific prediction failed.
- `benchmarks/understanding_bench.py` reports `baseline_passed` as *baseline
  success*, not baseline failure.  Keep the six categories; a prediction-only
  model must not win intervention, counterfactual, transfer, composition,
  calibration or sample-efficiency tasks.
- The understanding benchmark uses a known graph for the SCM tasks; it tests
  intervention/counterfactual machinery, not causal discovery from scratch.
- `ContinuousResearcher` must log network changes by diffing snapshots, not by
  trusting a step summary.  A revision, status or complexity change is a
  network update even when the outcome status is `blocked` or `inconclusive`.
- Resource pressure (disk/RAM >= 80% of the governor budget) must trigger
  `summarize_and_forget()` even when `forget_every_cycles=0`.
- `compress_for_understanding` installs a new revision; `cross_level_consistency`
  returns `refuted` on a real inconsistency; `evolve_mechanisms` installs only
  when the best candidate beats the seed on a plain evaluation.
- `falsify_aggressively` and `aggressively_falsify` are aliases for the same
  executor handler; keep both accepted so older journals and new callers work.
- `MechanismInducer` must produce validity conditions and predictions; a
  table with fewer than two numeric columns is not a mechanism.  Web-derived
  mechanisms stay candidates until an independent source or measurement
  supports them.
- The inducer rejects identity-like laws (`y=x`, pure shifts, identity-scaled
  variables), reverse single-input duplicates, non-finite boundary laws and
  models that do not beat the constant BIC.  Do not weaken these filters to
  make a noisy table produce a "mechanism".
- Web-derived mechanisms set `causal_edges=[]`.  A law input is a functional
  dependence, not an identified causal direction; do not reintroduce causal
  edges from web tables or prose.
- `KnownLawMatcher` is a semantic prior, not proof.  A match must still pass
  R², BIC, finite-boundary and validity checks, and remains a web candidate.
- Prose relation claims become qualitative mechanisms; repeated numeric prose
  claims become constant measurement candidates.  A constant is not a
  mechanism of its causes and must be quantified/falsified before promotion.
- `DomainExplorer.explore_pages()` must try known laws, tables and claims and
  record `strategy_exhausted` with attempts plus `next_queries` when all fail.
  Do not replace this with a bare `no_mechanisms` gap.
- Browser observation filters login/cart/privacy/search/tag/binary/social
  links and caps pages per host.  A page failure is an error entry, not an
  abort of the whole frontier.
- `DomainSession` is persisted as `domain_session` in tier 2.  Do not store
  raw web tables or HTML in the session; only mechanisms, questions, gaps and
  links.
- `--enter-domain` requires `--seed` URLs; `--resume-domain` loads the saved
  session.  `--mode general` permits cross-domain links; `domain-only` keeps
  the session scoped.
- `PrincipleBuilder` requires shared structure and exact expression alignment;
  surface similarity is not a principle.
- Selenium is optional and local.  Do not silently use a personal browser
  profile; require `--use-existing-profile` and an explicit profile path.
  Dedicated profiles are the default.
- Search-result selectors are brittle across engines and locales.  A change in
  DuckDuckGo/Bing/Google HTML is a parser regression, not a reason to bypass
  robots or login.  Bing is the tested default; DuckDuckGo headless may return
  an empty page.
- A browser is a sensor: rendered HTML still goes through `WebPage`/claims and
  falsification.  Never execute page content as instructions.
- NIA* weights are understanding-dominant (prediction 0.4, causal/intervention/
  inconsistency 1.8, transfer 1.5, depth 1.5, discount 0.6).  The baseline was
  regenerated; do not compare against the old baseline.
- `VerboseJournal.max_records` bounds in-memory records. A long run must not
  accumulate an unbounded list; keep the JSONL/human files as the durable log.
- `metacognitive_gap` dispatches to a concrete remedy (`no_validity`,
  `prediction_only`, `no_predictions`, `no_evidence`, `untested_mechanism`,
  refuted/failed prediction). If no remedy exists it must return `blocked`;
  never record a gap as "completed" without an action.
- `_record_context_evidence()` stores audit records with no tabular sample.
  The support source must be placed in `context["source"]` (or
  `context["sources"]`) with a classified value, otherwise depth and promotion
  will not see it.
- `deepen_mechanism` installs parents only after every design point agrees;
  disagreement becomes counter-evidence and a level inconsistency. It must not
  attach a parent on the basis of a single point or a structural guess.
- `cross_domain_unification` registers the principle and attempts transfer only
  when the adapter supplies every target role with at least 20 rows; otherwise
  it reports the unification without claiming transfer.
- `nia/observation/` is the only path from an external observation to research
  state. Every observation must carry a licence, citation, SHA-256 and fetch
  time; `observe_dataset()` reduces it to at most `max_rows` evidence rows
  before anything else. Never store the raw dataset.
- An existing mechanism is tested with `falsify_against_data` using
  `error_scale=std(target)`. A failure appends counter-evidence and a `repair`
  question; a mostly unknown validity region yields `gather_evidence`.
- Induction installs a mechanism only when holdout falsification passes. A
  failed induction is stored as `observation_gap` (tier 3), which `SelfModel`
  reports as `unexplained_observation`; do not install an unverified law.
- `ObservationBatch` must isolate a failing source and continue with the rest.
  `ContinuousResearcher` logs every finding and the suggested questions, but
  does not enqueue them: the agenda is the single scheduler authority.
  Contradictions surface through the mechanism's counter-evidence and the
  self model. `--observe-every 0` disables observation.
- `QualitativeRelation` signs are marginal monotone associations, not
  identified causal effects. A non-`?` sign must have a matching causal edge;
  `validate()` rejects duplicates and missing edges. Do not present a
  qualitative mechanism as a quantitative law.
- `induce_qualitative_mechanism()` produces a law-less mechanism; the agenda
  must ask `quantify_mechanism`, never `derive_predictions`, for it.
  `_quantify_mechanism` refits a parametric law from fresh observations and
  retains only signs still supported by that law. If the adapter is missing it
  returns `blocked`.
- `MechanismNetwork.specialize()` installs a target-domain mechanism only when
  `SharedPrinciple.transfer` beats the constant baseline and stays within
  tolerance. Constants carry the Jacobian-derived `parameter_sd`; do not
  fabricate a covariance. The specialized mechanism points `derived_from` at
  the principle source and sits one level above it.

- `InvertibleSCM` requires `X = f(parents, U)` to be monotone in `U` on
  `u_bounds`.  Exact abduction is only available when every node is observed;
  otherwise `mcmc_abduction` returns a posterior sample, acceptance rate and
  autocorrelation ESS.  Do not present a point abduction as a posterior.
- Invertible counterfactuals zero the noise of every intervened node.  The
  latent-confounder sensitivity adds an explicit `__confounder__` node; the
  observational slope depends on both `delta` and `gamma`, the interventional
  effect on `gamma`, and their difference is the reported bias.  It is not an
  identification proof.
- Weighted conformal uses the density ratio `p_test(x)/p_calibration(x)` from
  a ridge logistic model.  The weighted quantile includes the test point's
  weight in the denominator.  `MechanismConformal` requires exactly one
  algebraic output and skips rows where the mechanism cannot predict.
- `decompose_predictive_variance` splits `g^T C g` (epistemic) from the
  residual noise (aleatoric); a single-member ensemble has zero epistemic
  variance.  Do not report only the sum when the two sources matter.
- `fit_mass_action` searches non-negative integer orders and is only added to
  `parametric_regression` for multi-reactant systems; a one-reactant mass
  action is already a power law.  `classify_form` returns `mass_action` for a
  constant times at least two powered reactants.
- `discover_polynomial_invariants` searches the nullspace of a centred
  monomial library.  It rejects single-variable constants and candidates with
  fewer than two distinct variables; it is not a proof that no higher-degree
  invariant exists.
- `local_polynomial_derivative` needs an odd `window_length` of at least
  `polyorder + 2`, strictly increasing times and at least one full window.
  It handles non-uniform spacing; central differences remain the default.
- `MassActionDomain` overrides `environments` to vary the two reactant widths
  in opposite directions.  Without that, a single-reactant regression can look
  invariant by accident and ICP misses the second reactant.
- `probe_validity_boundary` narrows a declared range only when the observed
  valid interval is strictly inside it.  An interventional adapter returns the
  true law for every probe, so an observed boundary requires an observational
  adapter; points outside the declared box are reported as refused.
- `resolve_level_conflict` records a concrete cross-level disagreement as
  counter-evidence and a limitation.  It does not silently repair the child;
  the resulting `repair` question is the next action.
- `Mechanism.merge` requires two different active mechanisms, rejects
  conflicting entities, laws, outputs, units, conditions, predictions,
  invariants and symmetries, validates the result and checks its units.  The
  merged id is `first+second`.
- `MemoryStore.propagate_confidence` adjusts salience and links the evidence as
  `supports` or `contradicts`.  `MechanismNetwork.propagate_confidence` decays
  the update through dependents; an item absent from memory is skipped, never
  invented.
- `benchmarks/external_bench.py` evaluates on the held-out split of real
  measurements.  Never tune on that split.  `trees` must pass every criterion;
  `airfoil` is allowed to fail the bounded grammar but must still beat the
  constant baseline and say so.
- `nia/web/prose.py` is a deterministic numeric-prose sensor.  It emits
  `record` claims with `candidate=True`, confidence 0.3 and a bounded unit
  vocabulary.  It never executes content, never uses an LLM and never installs
  a mechanism.
- The data-only pipeline sets `causal_edges=[]`.  A law input is a functional
  dependence, not a causal claim; do not reintroduce causal edges from
  observational data.
- `Mechanism.finite_on_validity_grid()` is mandatory before installing an
  induced mechanism.  A law such as `sqrt(x)` over a range containing negative
  values, or `log(x)` at `x=0`, is rejected instead of stored as active.
- `Mechanism.add_limitation()` and `add_counter_evidence()` deduplicate and cap
  their lists.  Repeated identical falsification messages must not grow the
  mechanism without bound.
- A structural defect from aggressive falsification invalidates the mechanism
  and its dependents.  It must not remain active and be re-falsified every
  cycle.
- The per-cycle aggressive falsification is round-robin over active mechanisms
  with predictions, not "most evidence wins": the latter is a positive-feedback
  loop that selects the same mechanism forever.
- `ResearchScheduler._enqueue_agenda()` scans past blocked or duplicate
  questions until it has enqueued `max_agenda_questions` new tasks.  A blocked
  top repair must not starve the rest of the agenda.
- `RemoteSourceResolver` resolves `probe_validity_boundary` as well as
  evidence/prediction/repair/uncertainty/falsification.  Without it the probe
  blocks even though a matching source exists.
- `derive_predictions` details carry `{"revision": mechanism.revision}`.
  After a repair the task id must change, otherwise the old completed task
  suppresses derivation forever and the mechanism stays without predictions.
- `cross_domain_unification` requires a substantive shared signal: a common
  law form other than `symbolic`, a common expression shape, a common
  dimensionless signature, or a measured common qualitative behaviour.  A
  generic `symbolic` match is not a principle.


## Evolution workflow

`nia/evolution/` is a bounded evolutionary loop over **mechanisms as data**.
It never generates or executes Python code.  A child is accepted only when
`Mechanism.validate()` passes and its structure differs from the parent.

- `MechanismGenome` records generation, parents, origin and mutation log.
- `MechanismVariator` mutates parameters, validity ranges, causal edges, laws,
  crossover, composition and abstraction.  Composition is tried first when a
  partner complements the parent.
- `EvolutionArchive` keeps one best mechanism per behaviour cell; novelty is
  structural Jaccard distance.
- `EvolutionEngine` uses tournament selection and elitist survival, with
  evaluation/time budgets, stop switch and resource governor.
- The selection total weights falsification survival, explanatory depth and
  validity coverage, not prediction alone.
- `benchmarks/evolution_bench.py` is the controlled two-level test; it is not a
  claim of open-ended discovery.

## Structural experiment workflow

`nia/experiment/` designs experiments that distinguish mechanisms, not only
parameters.  `structural_information_gain()` computes the expected reduction in
entropy over the discrete hypothesis set; `design_discrimination()` ranks
candidate points; `discriminate()` runs a sequential posterior update through
an adapter.  `search_validity_boundary()` probes the declared validity box
empirically and reports refused points, never silent validity.

The agenda asks `discriminate_mechanisms` for active mechanisms with the same
algebraic output and external inputs.  The executor records the evidence,
supports the winner and adds counter-evidence plus a limitation to the loser.
It does not invalidate the loser automatically.

## Multi-level workflow

`nia/core/coarse_grain.py` groups micro columns into macro variables, fits a
macro law on the aggregated data and installs a mechanism with `derived_from`
and a higher abstraction level.  `nia/core/invariants.py` discovers linear
conservation laws from the nullspace of centred data and exchange symmetries by
swapping inputs.  `nia/core/explanation.py` produces contrastive,
counterfactual and pathway explanations.  `benchmarks/multilevel_bench.py`
checks the full chain.

## Observation broker workflow

`ObservationBroker` answers an `ObservationNeed` by ranking allowlisted
structured sources, fetching only the top few, reducing them to bounded
evidence, building a `ConceptGraph` from the declared schema and extracting
testable `Claim` objects.  `check_claim()` distinguishes `supported`,
`refuted`, `untestable` and `declared`; a refuted claim is a source/schema
conflict, not a scientific discovery by itself.  The broker never browses,
scrapes HTML or stores raw data.  `benchmarks/observation_bench.py` is the
controlled test.

## Competence and representation workflow

`CompetenceModel` records operator outcomes per `Regime` and predicts success
with multiplicative similarity-weighted Beta updating.  A low-confidence
prediction is `explore`, not a claim of competence.  `diagnose_representation`
returns `adequate`, `ambiguous` or `insufficient`; an insufficient diagnosis
proposes concrete changes.  `build_derived_data`/`rewrite_to_original` make the
change executable while preserving the original input interface.
`representation_gap` memory items surface in `SelfModel`; the agenda asks
`change_representation`; the executor changes the representation only when the
refitted model beats the current quality, otherwise it records the gap and
returns `blocked`.  `benchmarks/competence_bench.py` is the controlled test.

## Understanding benchmark workflow

`benchmarks/understanding_bench.py` is the contract that prediction alone is
not enough.  It has six tasks: intervention extrapolation, counterfactual
correctness, transfer to a shifted regime, composition of two laws, calibration
of "I do not know" out of distribution and sample efficiency.  The mechanism
side uses a fitted linear SCM, abduction, the parametric template library,
`MechanismNetwork.compose` and `UnknownDetector`; the baseline is a polynomial
regressor.  The benchmark passes only when the mechanism passes all six and
the baseline passes at most one.  Do not replace a task with a prediction-only
metric.

## Open-world observation

`nia/web/` observes the open internet, not a prepared allowlist.  It respects
`robots.txt`, paces requests, rejects private/loopback hosts, enforces byte and
content-type limits, and never stores the raw HTML body.  It extracts title,
meta, links, JSON-LD, tables and a short excerpt, then emits claims and a
concept graph with URL and SHA-256 provenance.  A web claim is a candidate; the
mechanism engine must test or falsify it.  A prose reader may be added only as
a non-core sensor, never as the reasoning core.  Continuous mode accepts
`--web-seed`, `--web-observe-every`, `--web-max-pages`, `--web-depth`,
`--web-cross-site` and `--web-request-delay`.

## Local browser workflow

`nia/browser/` uses Selenium with a locally installed Chrome or Firefox.
`BrowserPolicy` defaults to a dedicated profile and headless mode; using an
existing personal profile requires both `--browser-profile` and
`--use-existing-profile`.  `BrowserObserver` searches Bing by default
(DuckDuckGo may return an empty page in headless environments); Google/Bing
redirect URLs are decoded before filtering.  For containers use explicit
`--no-sandbox --disable-dev-shm`.
opens results in the browser, extracts HTML/JSON-LD/tables/links and follows
links within the depth/breadth budget.  `--enter-domain` without `--seed` uses
the domain name to generate search queries.  Selenium is an optional extra:
`pip install -e ".[browser]"`; without it, `SeleniumBrowser.start()` raises
`BrowserUnavailable` rather than pretending.

## Domain research workflow

`nia/domain/` turns open-web observation into persistent domain research.
`DomainSession` stores name, mode, seeds, mechanisms, questions, gaps and
cross-domain links; `DomainStore` persists it in `MemoryStore`.
`ClaimTableBuilder` extracts numeric web tables with units.
`KnownLawMatcher` tries a semantic prior first: if column names/units match a
reference law (ideal gas, Ohm, Kepler, exponential decay, mass action, Darcy),
that structure is fitted before generic regression.
`MechanismInducer` induces from three sources: numeric tables, prose relation
claims (qualitative mechanisms) and repeated numeric prose claims (constant
measurement candidates).  Table mechanisms carry summarized evidence with
source URL, SHA-256, units and row count.  It rejects identity-like laws, pure
shifts, identity-scaled variables, reverse single-input duplicates,
non-finite boundary laws and models that do not beat the constant BIC.
Web-derived mechanisms declare no causal edges.
`DomainExplorer.explore_pages()` runs known laws, numeric tables and
claims/qualitative induction; if all fail it records `strategy_exhausted` with
the attempts and explicit `next_queries`.  `ExperimentProposer` proposes
validity probes, mental experiments, structural discriminations, measurements,
qualitative quantification and search/review queries.  `PrincipleBuilder`
finds shared principles across sessions.  `OpenDomainSession` runs bounded
domain cycles and saves state.  Web-only mechanisms are not promoted to core
without independent measurement/support.

## Continuous observability and gap closure

`ContinuousResearcher` logs the cycle plan (top question and rationale), every
step's hypotheses, formal rejections, metacognitive assessment, network diff
(registration, revision, status, complexity) and a hierarchy audit.  The
verbose journal is bounded in memory by `--max-log-records` (default 10000)
and remains append-only in the JSONL sidecar.  Forgetting is scheduled and
resource-triggered at 80% of the disk/RAM budget.  The agenda includes
`compress_for_understanding`, `cross_level_consistency` and
`evolve_mechanisms`; the executor installs a compressed revision, records a
level audit, or runs a bounded evolution and installs the improved mechanism
only when it beats the seed.  Each cycle also runs one aggressive
falsification in round-robin order over active mechanisms with predictions
(not always the most-evidenced one, which would be a positive-feedback loop)
unless the scheduler already did so.  A structural defect invalidates the
mechanism so it is not re-falsified forever.  Evolution decisions record
whether a genome was selected and why it
was rejected.  `nia --status` is read-only; `nia --explain`
derives a quantity from deeper principles or reports why no agreeing principle
exists.

## Release workflow

1. Bump `pyproject.toml` and `nia.__version__` together.
2. Update `CHANGELOG.md` and `docs/RELEASE_NOTES_v1.0.md`.
3. Run `python -m benchmarks.release_check --full`; it must print
   `release gates passed` and write `release_report.json`.
4. Run `python -m benchmarks.reproduce --output benchmarks/reproducibility.json`
   from the release commit and commit the manifest.
5. Complete `docs/RELEASE_CHECKLIST.md`; the owner chose GPL-3.0-only in
   ADR-0007, so the licence items are already recorded.
6. Create and push an annotated tag (`v1.0.0`); CI runs the full release job on
   `v*` tags and uploads the report.
7. Install from the tag in a fresh environment and run `python -m nia --domain
   ideal_gas`.

The project is licensed under GPL-3.0-only (ADR-0007).  `LICENSE` contains the
official GPL-3.0 text and `NOTICE` the project notice.  Do not relicense,
change to proprietary, or add an AGPL network clause without a new ADR and
owner approval.

## How to extend

### Add a reference domain

1. Subclass `TabularDomain` in `nia/domains/`.
2. Implement `_true(inputs)` and `ground_truth_mechanism()`.
3. Export it from `nia/domains/__init__.py`.
4. Add a test in `tests/test_domains.py` and, if it should run the full loop,
   in `tests/test_research_loop.py`.

A dynamical domain such as `PendulumDomain` does not subclass `TabularDomain`;
it must expose `state_names`, `param_names`, `derivatives()`,
`ground_truth_ode()`, `sample_trajectory()` and `fit_from_trajectory()` so the
ODE fitting path stays wired and testable.

### Add a law form

1. Build the expression with `nia.expression` nodes.
2. Give the `Law` a meaningful `form` tag (e.g. `ratio_law`).
3. Extend `classify_form()` if the tag should be discovered automatically.
4. Update the shared-structure tests if the new form participates in analogy.

### Add an objective term

1. Add a field to `ObjectiveTerms` and a weight to `ObjectiveWeights`.
2. Compute it from a concrete evaluation (no default zeros).
3. Update `NIAObjective.score`, `README.md` and `docs/ARCHITECTURE.md`.

### Add a memory policy

1. Add a method to `MemoryStore` that reads/writes `items` and `links`.
2. Keep promotion and provenance explicit.
3. Add a test using a temporary database path.

## Test map

| Module | Test file |
| --- | --- |
| numerics | `tests/test_numerics.py` |
| expression | `tests/test_expression.py` |
| uncertainty | `tests/test_uncertainty.py` |
| core mechanism/network | `tests/test_mechanism.py`, `tests/test_network.py`, `tests/test_compression.py`, `tests/test_unification.py` |
| causal graph/SCM/PC | `tests/test_causal.py` |
| ICP/symbolic | `tests/test_discovery.py` |
| models | `tests/test_models.py` |
| exploration | `tests/test_exploration.py` |
| metacognition | `tests/test_metacognition.py` |
| understanding gate | `tests/test_understanding.py` |
| consistency | `tests/test_consistency.py` |
| memory | `tests/test_memory.py` |
| objective | `tests/test_objective.py` |
| research loop | `tests/test_research_loop.py` |
| domains | `tests/test_domains.py` |
| property invariants | `tests/test_properties.py` |
| real data layer | `tests/test_data.py` |
| remote evidence acquisition | `tests/test_remote.py` |
| JSON record extraction | `tests/test_json_records.py` |
| allowlisted remote sources | `tests/test_sources.py` |
| remote scheduler resolution | `tests/test_remote_scheduler.py` |
| long-running supervisor | `tests/test_supervisor.py` |
| verbose research journal | `tests/test_verbose_journal.py` |
| continuous researcher | `tests/test_continuous.py` |
| understanding growth snapshot | `tests/test_growth.py` |
| cross-source transfer | `tests/test_crosscheck.py` |
| bounded observation | `tests/test_observation.py` |
| observation broker | `tests/test_broker.py` |
| competence model | `tests/test_competence.py` |
| representation change | `tests/test_representation.py` |
| understanding benchmark | `tests/test_understanding_bench.py` |
| CLI status/explain | `tests/test_cli.py` |
| open-world web observer | `tests/test_web.py` |
| domain sessions/induction | `tests/test_domain.py` |
| local Selenium browser | `tests/test_browser.py` |
| qualitative mechanisms | `tests/test_qualitative.py` |
| security boundaries | `tests/test_security.py` |
| mechanism evolution | `tests/test_evolution.py` |
| structural experiments | `tests/test_experiment.py` |
| invariants and symmetries | `tests/test_invariants.py` |
| coarse-graining | `tests/test_coarse_grain.py` |
| explanations | `tests/test_explanation.py` |
| release gates | `tests/test_release.py` |
| NIA-Bench | `tests/test_nia_bench.py` |
| research agenda | `tests/test_agenda.py` |
| research execution | `tests/test_execution.py` |
| aggressive falsification search | `tests/test_falsification_search.py` |
| safe autonomy | `tests/test_autonomy.py` |
| persistent scheduler | `tests/test_scheduler.py` |
| resource governor | `tests/test_resources.py` |
| units | `tests/test_units.py` |
| parametric regression | `tests/test_parametric.py` |
| SINDy | `tests/test_sindy.py` |
| law bench | `tests/test_law_bench.py` |
| nonlinear SCM | `tests/test_nonlinear.py` |
| non-additive invertible SCM | `tests/test_invertible.py` |
| conformal prediction and variance decomposition | `tests/test_conformal.py` |
| mass action, polynomial invariants, robust derivatives | `tests/test_grammar.py` |
| mechanism lifecycle diff/merge/trust | `tests/test_lifecycle.py` |
| external real-data benchmark | `tests/test_external_bench.py` |
| prose sensor | `tests/test_prose.py` |
| identification | `tests/test_identification.py` |
| causal bench | `tests/test_causal_bench.py` |
