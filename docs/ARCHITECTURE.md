# NIA architecture: vision-to-code map

This document is the map between the NIA vision and the implementation.
`docs/VISION.md` is the supreme direction; this document explains how the code
serves it. If the code and this document disagree, the code is wrong or the
document is stale; both must be fixed together.

## 1. The sixteen architectural rules

| # | Rule (vision §13) | Where it is enforced |
| --- | --- | --- |
| 1 | Understand, do not memorise | `Mechanism` stores executable laws, not lookup tables; `research/loop.py` refits and falsifies. |
| 2 | Core is not an LLM | No token model, no text corpus, no next-token objective anywhere in `nia/`. |
| 3 | Language is not the substrate | Knowledge is `Expr` trees, distributions, graphs and mechanisms; prose is only I/O. |
| 4 | Structured mechanisms are the unit | `core/mechanism.py` (`Mechanism`, `Law`, `ValidityCondition`, `Prediction`). |
| 5 | Correlation is not causation | `causal/graph.py` d-separation and backdoor sets; `causal/scm.py` do-calculus; `discovery/invariance.py` ICP. |
| 6 | Every model has validity conditions | `Mechanism.validity_conditions`; `predict(strict=True)` raises outside them. |
| 7 | Models yield falsifiable predictions | `Mechanism.derive_predictions`; `research/falsification.py`. |
| 8 | Intervention and counterfactual reasoning | `LinearGaussianSCM.do`, `counterfactual_distribution`, `counterfactual_point`; `causal/invertible.py` non-additive SCM with MCMC abduction and latent-confounder sensitivity; `mechanism_intervention_error`. |
| 9 | Actively seek own errors | `research/falsification.py` random search plus local hill-climbing; `critique` stage. |
| 10 | Estimate own uncertainty | `uncertainty.py`; `metacognition/calibration.py`; `metacognition/conformal.py` weighted conformal and epistemic/aleatoric decomposition; `models/bayesian.py` epistemic/aleatoric split. |
| 11 | Recognise the unknown | `metacognition/novelty.py` (`NoveltyDetector`, `assess`); OOD status is `unknown`. |
| 12 | Plan exploration | `exploration/active.py` expected information gain; `plan` stage. |
| 13 | Connect domains | `core/network.py` `find_shared_structure`, `cross_domain_links`; `classify_form` including `mass_action`; `discover_polynomial_invariants`. |
| 14 | Preserve evidence provenance | `core/evidence.py`; `memory/store.py` links and `provenance_closure`; unit maps in `Mechanism.unit_map`. |
| 15 | Respect limited resources | `resources.py` budgets; bounded symbolic grammar; SQLite storage; working-memory capacity eviction. |
| 16 | Change and replace own models | `MechanismNetwork.replace/invalidate/history`; `Mechanism.diff/merge`; `MemoryStore.propagate_confidence`; memory `supersedes`; loop `update`. |

## 2. Data flow

```
            ┌──────────────┐
            │   domain     │  _true() only generates observations
            └──────┬───────┘
                   │ sample / environments
                   ▼
 observe ──► evidence (tier 4)
                   │
                   ▼
 analyze ──► ICP + PC ──► candidate parents
                   │
                   ▼
 hypothesize ──► symbolic regression ──► hypothesis set ──► posterior
                   │
                   ▼
 test_invariance ──► per-environment refit ──► stable constant?
                   │
                   ▼
 plan ──► expected information gain ──► experiment point
                   │
                   ▼
 verify ──► collect replicates ──► posterior update ──► prediction check
                   │
                   ▼
 critique ──► active falsification + holdout check
                   │
                   ▼
 update ──► mechanism network + memory (tier 3 → 2)
                   │  + parameter and prediction consistency
                   ▼
 generalize ──► transfer error + shared structure vs. another domain
                   │
                   ▼
 evaluate ──► NIA* terms + metacognitive status distribution
```

## 3. Formal definitions used by the code

### 3.1 Mechanism

A mechanism carries all twelve parts of vision §5:

| Vision part | Field |
| --- | --- |
| 1. Entities | `Mechanism.entities` |
| 2. Properties | `Entity.properties` (`Property`) |
| 3. Relations | `Mechanism.relations` (`Relation`) |
| 4. Rules of change | `Mechanism.laws` (`Law`) |
| 5. Causal links | `Mechanism.causal_edges` |
| 6. Mathematical description | `Mechanism.math_description` |
| 7. Initial and boundary conditions | `Mechanism.initial_conditions`, `Mechanism.boundary_conditions` |
| 8. Validity conditions | `Mechanism.validity_conditions` |
| 9. Predictions | `Mechanism.predictions` |
| 10. Evidence | `Mechanism.evidence_ids` (resolved through memory) |
| 11. Uncertainty | `Law.params` distributions |
| 12. Limitations and counter-evidence | `Mechanism.limitations`, `Mechanism.counter_evidence` |

The twelve parts are therefore not a subset: every one has a concrete field,
and `Mechanism.validate()` rejects structural inconsistencies.

Mechanisms also carry their place in a multi-level explanation:
`abstraction_level` (0 = directly induced, higher = more general) and
`derived_from` (mechanism ids from which this one was generalised).
`validate()` rejects self-reference, duplicates and a derived mechanism whose
level was not raised.  `explain_from_deeper_principles()` tries to reproduce
the mechanism's algebraic prediction from active mechanisms at a strictly lower
level and returns `agreed=False` with the formal reason when none agrees.
`generate_falsifying_conditions()` builds executable probes from the declared
structure (validity boundaries, points outside the region, parameter values at
the two-sigma edge and every causal edge); `FalsifyingCondition.evaluate()`
runs a probe and reports whether the mechanism violated it.

`MechanismNetwork.compose` merges all twelve parts rather than only laws,
entities and edges.  Duplicate law outputs are rejected, identical entities
are compared by their serialised value, and conflicting initial or boundary
conditions raise instead of being silently dropped.

### 3.2 Structural causal model

For a DAG `G` and weights `B`, the linear-Gaussian SCM is

```
X = B X + U + c,        U ~ N(0, diag(σ²)),        A = (I − B)⁻¹
```

so `X = A(U + c)`. An intervention `do(X_k = v)` removes all edges into `k`,
sets `c_k = v` and `σ_k = 0`.

Counterfactuals use the three steps:

1. **Abduction.** Given evidence `X_E = e`, compute the posterior exogenous
   distribution `p(U | e)` by Gaussian conditioning on `A_E U = e − A_E c`.
2. **Action.** Replace the model with `do(interventions)` and remove the
   abducted exogenous noise of every intervened variable.  This makes the
   intervened value exactly the requested constant; otherwise evidence that
   informs `U_k` would leak into `X_k`.
3. **Prediction.** Push the posterior `U` through the mutilated structural
   matrix `A_do`.

The implementation is exact for linear-Gaussian models.

### 3.3 Backdoor criterion

A set `Z` is a valid adjustment set for `X → Y` iff

1. no element of `Z` is a descendant of `X`, and
2. `Z` d-separates `X` and `Y` in the graph with all edges **out of** `X`
   removed.

`CausalGraph.is_valid_adjustment` implements exactly this test, and
`backdoor_adjustment_sets` enumerates valid sets by increasing size.

### 3.4 d-separation

`CausalGraph.d_separated(x, y, z)` takes the ancestral subgraph of
`{x, y} ∪ z`, moralises it (connects co-parents), removes `z`, and checks
whether `x` and `y` remain connected. This is the standard moralisation
criterion.

### 3.5 Invariant Causal Prediction

For each predictor subset `S`, ICP fits `Y ~ 1 + X_S` separately in every
environment and tests:

- coefficient homogeneity across environments using a chi-square statistic
  `Q_j = Σ_e (β_ej − β̄_j)² / se_ej²` with `n_env − 1` degrees of freedom;
- residual-variance comparability using a robust ratio guard
  (`max var / min var ≤ 25`) rather than Bartlett's test, which is
  over-sensitive when variances are near zero.

The estimated parents are the intersection of all statistically invariant
sets. The loop also performs a nonlinear analogue: hold the discovered
functional form fixed and refit its constant in each environment.

### 3.6 Symbolic regression

The grammar generates structures `g(x)` over the input variables, constants
`1` and `2`, binary operations `+ − × ÷ ^`, and unary operations
`sin, cos, exp, log, sqrt`. Each candidate is `y ≈ a · g(x)` (or `y ≈ g(x)`),
with `a` fitted in closed form:

```
a = <g, y> / <g, g>
```

Candidates are ranked by BIC:

```
BIC = n ln(RSS / n) + k ln(n)
```

where `k` is the expression complexity plus the free constant.

The research loop fits the grammar only over the candidate parents produced by
the analysis stage.  The induced law's inputs and causal edges are then derived
from the variables the selected expression actually uses, never from every
input the domain exposes.

### 3.7 NIA* objective

```
NIA* = argmin_M [ L(M) + αE_p + βE_c + γE_t + δE_i + εE_k + ζE_u + ηE_r
                  + θ(1 − D(M)) ]
```

with:

- `L(M) = Mechanism.complexity() / complexity_reference`
- `E_p = RMSE(y, ŷ) / std(y)` on held-out data
- `E_c = |edges(G_true) Δ edges(G_est)| / |edges(G_true) ∪ edges(G_est)|`
- `E_t` = the same normalised RMSE on a shifted environment
- `E_i` = mean normalised discrepancy of interventional means
- `E_k = ConsistencyReport.penalty()`
- `E_u = CalibrationReport.ece`
- `E_r = H(posterior) / log(K)` after verification
- `D(M) = 0.30·causal + 0.25·interventional + 0.20·transfer + 0.15·derivation
  + 0.10·compression`, each an explicit support indicator

All terms are non-negative and computed from a concrete evaluation.
`ObjectiveWeights` defaults give causal, interventional, transfer and
consistency terms more weight than pure prediction; the prediction weight is
further multiplied by `1 − prediction_understanding_discount · D(M)`, so a
prediction-only model cannot win on fit alone.  `evaluate_model()` requires
`support_sources` and computes `D(M)` from them; there is no silent default.

### 3.8 Calibration and conformal prediction

- `gaussian_calibration_report` reports empirical coverage at nominal levels
  and `ECE = mean |coverage − nominal|`.
- `SplitConformal` stores absolute residuals and uses the finite-sample
  quantile `ceil((n+1)·level)/n`, giving marginal coverage without a Gaussian
  assumption.
- `NoveltyDetector` uses squared Mahalanobis distance and a chi-square tail
  probability; `assess` maps novelty and epistemic variance to
  `known / uncertain / unknown`.
- `expected_calibration_error` uses closed-left bins so a confidence of exactly
  `0` is counted rather than silently dropped.
- `conflicting_explanations` reports hypotheses whose validation posterior is
  too high to ignore; a single dominant explanation yields an empty list.

The data pipeline integrates the layer: `SplitConformal` calibrates on
validation residuals and reports test coverage at 0.9; `conflicting_explanations`
reports competing hypotheses from the validation posterior; and the NIA-Bench
calibration task exercises `assess` (in-distribution `known`,
out-of-distribution `unknown`).  `expected_calibration_error` is a tested
binary-confidence utility; regression tasks use `gaussian_calibration_report`.

### 3.9 Dynamical models and uncertainty

`ODEModel.fit` stores both the marginal parameter distributions and the full
joint parameter covariance from the least-squares Jacobian.
`ODEModel.trajectory_uncertainty` samples that joint Gaussian when it is
available, preserving parameter correlations; it falls back to independent
marginal sampling only for models constructed without a joint covariance.
`PendulumDomain.fit_from_trajectory` wires this fitting path to the reference
domain.

### 3.10 Real-data layer

`nia/data/` is the boundary between measured reality and the mechanism
engine.  It never uses a ground-truth mechanism to fit.

- **Schema** (`schema.py`): every column has a name, unit, role
  (`input`/`target`/`context`/`time`) and optional hard bounds.  Missing,
  extra, non-finite or out-of-range data is rejected.
- **Readers** (`io.py`): CSV and whitespace tables use the standard library;
  `CsvLayout` handles a metadata preamble (`header_marker`), comment lines,
  header renaming, column selection and literal missing-value sentinels, which
  real scientific sources emit.  `skip_missing_rows` drops such rows and
  records the count in `Dataset.metadata`.  Parquet, Arrow IPC and Feather use
  the optional `pyarrow` dependency and raise a precise error when it is
  absent.
- **Registry** (`registry.py`): SQLite metadata store with schema, path,
  provenance and creation time; measured rows are not duplicated into it.
- **Leakage** (`leakage.py`): forbidden/target-derived input names, near-perfect
  target correlation and temporal leakage (training on the future) are
  reported before any model is fitted.  A non-empty report aborts the
  pipeline.
- **Adapters** (`adapters.py`): simulation can generate and intervene;
  historical data can only be sampled; a callable adapter executes a real
  user-supplied experiment.  Capability is explicit in `can_intervene`.
- **Remote evidence** (`remote.py`): structured sources enter only through an
  explicit `RemotePolicy` host allowlist (there is no default), `https` by
  default, with no credentials, fragments or non-default ports, no redirects,
  a hard `max_bytes` and a content type that maps to a validated reader.  Each
  accepted fetch carries a SHA-256 snapshot and a UTC timestamp; the body is
  parsed in memory and is not archived as raw data.
- **Allowlisted sources** (`sources.py`): a `RemoteSource` declares its URL,
  schema, units, licence, citation and `CsvLayout`; `SourceRegistry` derives the
  host allowlist from those declarations and rejects a source without a licence
  or citation.  NASA POWER rows with the `-999` sentinel are dropped and
  counted in dataset metadata, never parsed; the production parameter set
  excludes delayed CERES solar products.  `nasa_power_daily_source` builds a
  NASA POWER daily point source
  with the units and bounds published by the API.
- **Pipeline** (`pipeline.py`): observe → validate → split → discover →
  select → falsify → calibrate → evaluate.  Selection uses BIC on the training
  fit; validation RMSE and posterior are reported.  Small cross-sectional
  datasets can use an interleaved stratified split over an input column.
  Holdout falsification uses a normalized error scale (`std(target)`) rather
  than a per-row ratio when the target scale is large.
- **No fabricated objective terms**: without a ground-truth graph, SCM or
  shifted environment, causal, transfer, intervention and cross-mechanism
  terms are reported as unavailable, not as zeros.

Bundled real datasets (`trees`, `airfoil`) carry source, citation, units and
schema in `nia/data/files/README.md`.  The `trees` slice discovers
`Volume ≈ a · Girth²`; the `airfoil` slice honestly reports that the simple
grammar fails the tolerance.

### 3.11 Parametric laws, units and SINDy

Phase 2 adds three discovery layers:

- `discovery/parametric.py` fits a bounded library of interpretable templates
  (power law, product of powers, exponential growth/decay, sinusoid,
  affine/quadratic, ratio) with nonlinear least squares.  Each model carries a
  full parameter covariance and a BIC score; `false_discovery_guard` provides
  a permutation-test false-discovery guard on demand.  The library is explicit;
  this is not an unbounded expression search.
- `discovery/units.py` represents units as exponents over seven base
  dimensions.  Addition/subtraction require equal dimensions, multiplication
  and division combine them, powers require a numeric constant exponent, and
  `sin/cos/exp/log/tanh` require dimensionless arguments.  Numeric constants
  are treated as dimensionless, so parameter units must be declared explicitly.
- `discovery/sindy.py` estimates derivatives with central differences and fits
  a sparse coefficient matrix with STLSQ over a polynomial (optionally `sin`)
  library.  `SINDyModel.to_odemodel()` produces an executable `ODEModel`.

`benchmarks/law_bench.py` checks five reference laws: ideal gas, Ohm, Kepler,
exponential decay and the pendulum.  The first four also pass dimensional
checks; the pendulum is validated by SINDy coefficients and simulation.
NIA-Bench includes this suite as its `laws` task.

### 3.12 Nonlinear SCM and identification

Phase 3 extends causal reasoning beyond the linear-Gaussian case:

- `causal/nonlinear.py` defines `X = f(parents) + U` with serialisable `Expr`
  mechanisms and independent Gaussian noise.  `do` replaces the structural
  equation of an intervened node with a constant.  Abduction uses multi-start
  penalised least-squares optimization (`abduction`) and importance sampling
  with a Gaussian soft-evidence kernel (`posterior_noise_samples`);
  counterfactuals push the posterior noise through the mutilated model, which
  removes incoming edges and zeroes the noise of intervened nodes so the
  intervention value is exact.
- `causal/identification.py` implements front-door sets, the graphical
  single-instrument criterion, linear front-door and Wald IV estimators, and
  linear omitted-variable sensitivity bounds.
- `fit_nonlinear_scm` fits one parametric structural equation per node using
  the Phase 2 template library.
- `benchmarks/causal_bench.py` checks nonlinear intervention and
  counterfactual error, front-door/IV detection and estimation, and sensitivity
  bounds with known ground truth.

### 3.13 Mechanism network v2, semantic consistency, agenda and resources

The vision requires mechanisms to be connected, revisable and subordinate to
understanding.  The implementation adds:

- **Revision and invalidation.** `Mechanism` carries `revision`, `status`,
  `supersedes`, `invalidated_by` and `unit_map`.  `MechanismNetwork.replace()`
  keeps the id, increments the revision, archives the old model and recursively
  invalidates dependent mechanisms.  The replacement itself stays active; only
  its dependents are invalidated.  `history()` exposes the archive.
- **Queries, hierarchy and abstraction.** `producers_of()`, `explain()` and
  `hierarchy()` answer which mechanisms produce a quantity, what they depend on,
  and which composites contain which parts.  `build_hierarchy()` validates the
  explicit multi-level graph from `derived_from` and composition edges and
  raises on an unknown parent, a cycle or a child that is not strictly above
  its parent.  `detect_inconsistencies_across_levels()` checks that parents
  reproduce child predictions on a design grid and reports relative deviations.
  `abstract()` substitutes the producing laws to eliminate internal variables
  and expose an explicit external interface.
- **Deeper analogy.** `find_shared_structure()` combines law forms, causal
  motifs, canonical expression shapes (variable/parameter names abstracted),
  dimensionless signatures from `law_dimensionless_signature()` and measured
  qualitative behaviour (increasing, decreasing, constant, non-monotone).
  Qualitative behaviour is measured only when every input has an explicit
  range or positive validity condition; otherwise it is marked unmeasured and
  is never guessed.  Surface form alone is not enough; a ratio law and a
  product law are distinguished even when both use the same number of symbols.
  `register_principle()` stores a `SharedPrinciple` and `principle_for()` /
  `has_principle()` prevent duplicate unification of the same pair.
- **Unit-aware consistency.** `check_mechanism_units()` validates every law of a
  mechanism with a declared `unit_map`; missing or mismatched units are
  reported, not ignored.  `MechanismNetwork.add()` and `replace()` reject a
  mechanism that fails this check, so an inconsistent model cannot enter the
  network.
- **Research agenda and execution.** `ResearchAgenda` ranks the next repair,
  evidence, prediction, uncertainty, conflict, shared-structure, deepening,
  principle-seeking, cross-domain-unification, metacognitive-gap or
  quantification question from the network.  Prediction-only mechanisms receive a deterministic score
  penalty on prediction-centric questions and a boost for `deepen_mechanism`.  `ResearchExecutor` tests predictions, gathers evidence, derives
  new falsifiable predictions, checks shared structure, reduces uncertainty by
  refitting and repairs a mechanism by refitting it from fresh observations and
  replacing its revision.  Repair and uncertainty reduction require an adapter
  that can generate new experiments.  It persists every mutation back to memory
  and returns `blocked` when it lacks an adapter or a candidate model; it never
  fabricates an experiment.  The loop reports `next_question` and can execute
  it with `run_next()` / `--execute-next`.
- **Resource governor.** `ResourceGovernor` enforces the 32 GB RAM / 5 TB disk /
  4 GB VRAM envelope; `MemoryStore.enforce_budget()` checks its footprint and
  the research loop uses the default governor.  `BranchLimit` adds a per-target
  step/time/RAM ceiling; the scheduler charges a branch before execution and
  marks it blocked when the branch is exhausted, so effort is reallocated
  instead of looping on one mechanism.
- **Storage is subordinate.** The evidence archive is an audit trail, not a
  data lake. Storage and performance migration are trigger-based; success is
  measured by explanatory compression and NIA*, not bytes or record counts.
- **Understanding-aware benchmark.** NIA-Bench tags every task explicitly as
  `measurement` or `understanding` (the category is a required keyword-only
  field, not a default) and reports `understanding_pass_rate` over the
  `understanding` subset only.  `measurement` covers the accuracy of a numeric
  procedure on the observed sample (prediction, calibration, design selection,
  real-data fit); `understanding` covers causal identification, intervention,
  transfer, compression and law induction.  A measurement task can therefore
  never inflate the understanding score.

### 3.14 Mechanism compression

`Mechanism.compressed()` / `MechanismNetwork.compress()` implement the first
conservative compression step.  A parameter is removed only when:

1. its 95% credible interval contains a neutral value (1 for
   multiplication/power, 0 for addition), and
2. every occurrence of the parameter in the law is in that neutral role, and
3. the candidate mechanism is structurally smaller, and
4. the candidate reproduces the original predictions on a design grid derived
   from the mechanism's validity conditions within `rtol`.

The compressed mechanism preserves entities, causal edges, evidence and
predictions.  `MechanismNetwork.compress()` installs it as a new revision;
a failed attempt leaves the network unchanged.  This is model compression for
understanding, not data compression or storage scaling.

`MechanismNetwork.compress_for_understanding()` adds two conservative steps:
removing a validity condition implied by a stricter condition in the same list,
and removing an entity that no law, edge, relation, condition or unit map
references.  Each step must validate, reduce complexity and reproduce the
predictions on the design grid; the accepted region may not grow.  The
resulting mechanism is installed as a revision and carries the `[compressed]`
marker.

### 3.15 Cross-domain unification and transfer

`MechanismNetwork.unify(id_a, id_b)` combines the structural overlap from
`find_shared_structure()` with an exact recursive alignment of the two law
expressions.  It returns a `SharedPrinciple` only when:

1. the structural score is above the threshold,
2. a common law form and a common expression shape exist,
3. a common causal motif or dimensionless signature exists,
4. if qualitative behaviour was measured for both mechanisms, they share at
   least one qualitative signature, and
5. the expression trees align exactly, with a bijection between declared
   inputs and between parameters.

The principle replaces concrete names with roles (`output`, `input_0`, ...,
`parameter_0`, ...).  `MechanismNetwork.specialize(principle, train, holdout)`
instantiates the target-domain expression, refits constants with a Jacobian
covariance, verifies the transfer against the constant baseline and installs a
specialized mechanism with `derived_from` pointing at the principle source.  `SharedPrinciple.transfer(train, holdout)` maps roles to a
target domain, refits only the free constants, and reports the holdout error,
the constant-baseline error, the fitted parameters and whether the transfer is
accepted.  A transfer that only reproduces the target mean is rejected.  The
research loop performs this transfer in `generalize()` and reports
`unification` and `cross_domain_transfer` in the result; when the shapes do not
align it reports that no transferable role principle exists.

### 3.16 Evidence archive policy

`Evidence.summarized()` and `Dataset.to_evidence(max_rows=32)` keep the
evidence archive bounded: at most `max_rows` rows, selected as first, last,
per-column extremes and an even fill, plus full-column summary statistics and
the original row count in `context`.  Full observations remain outside the
archive in the source dataset or the live research loop.  The archive is for
provenance and audit, not for replaying or learning from stored raw data.

### 3.17 Safe autonomy, checkpointing and audit

`nia/research/autonomy.py` provides the first autonomy increment:

- `ResearchJournal` is an append-only SQLite audit log (`approval`, `task`,
  `resource`) plus a `completed_tasks` checkpoint table;
- `task_id_for_question()` derives a deterministic id from the question kind,
  target and details, so an unchanged completed task is skipped on resume;
- `AutonomousResearcher` selects the next unattempted, uncompleted question,
  asks an `ApprovalPolicy`, executes it with `ResearchExecutor`, records the
  outcome and marks successful outcomes as completed;
- `DenyExternalActions` is the default policy: internal adapters are allowed,
  external experiment actions are denied unless explicitly allowed;
- `FileStopSwitch` and step/time limits bound the session; the resource
  governor is checked before every step;
- `load_network_from_memory()` rebuilds an active network from persisted
  mechanisms after a restart.

The journal is a small audit trail, not a data store.  A blocked task is not
marked completed, so a later session can retry it; a completed task is skipped
idempotently.

`ResearchScheduler` adds a persistent priority queue over the same journal.
It merges newly generated agenda questions into the queue, executes the
highest-priority queued task, and checkpoints the queue state after every step.
On restart, a task left in `started` state is recovered: an internal task is
requeued because it is safe to retry, while an external task is moved to
`needs_review` and is not retried automatically.  `pending_reviews()` and
`resolve_review()` implement the human-in-the-loop decision.  Stale queued
questions are cancelled when they no longer appear in the agenda.

### 3.18 Multi-level understanding, forgetting and continuous mode

`nia/metacognition/understanding_assessment.py` separates predictive success
from understanding.  `SupportSignals` records causal, interventional, transfer,
derivation, compression and prediction-only status;
`explanatory_depth()` turns them into the `D(M)` used by NIA*.  Evidence
sources are classified centrally (`core/evidence.py`) so `synthetic:*` counts
as simulation, `intervention:*` as intervention and `transfer:*` as transfer.
`SelfModel` maintains known unknowns, unresolved conflicts, refuted and
untested mechanisms and prediction-only gaps.  `UnknownDetector` classifies
points as known, uncertain or unknown from novelty and epistemic spread; the
executor uses it to measure how much of a mechanism's validity region new
evidence actually covers.

`MemoryStore.summarize_and_forget()` implements bounded forgetting.  For an
active mechanism with supported predictions and no refutation or
counter-evidence, key evidence cited by a supported prediction and the newest
evidence are kept; the rest is replaced by one `summary_<id>` item that records
the source names, row count and removed ids.  Provenance links are re-pointed
to the summary and predictions are rewritten to cite it.  A global
`max_evidence_items` cap removes only unreferenced, non-summary evidence.  The
default policy vacuums SQLite so the freed pages are actually reclaimed.
Promotion to tier 2 or tier 1 requires understanding support, not just an
evidence count.

`ContinuousResearcher` is the production continuous path used by
`nia.supervise`: it wraps `Supervisor` (no duplicated cycle, restart or MTTR
logic), passes the remote `refresher`, logs a metacognitive assessment before
each cycle and after each step, logs hypotheses, rejections and falsification
probes, records the next agenda question with its rationale, and runs bounded
forgetting on a configurable cadence.  `VerboseJournal` keeps at most
`max_records` records in memory so a seven-day run does not grow without bound.

### 3.19 Multi-source remote research and the supervisor

The remote path is deliberately narrow:

- `bootstrap_from_source()` is an explicit operator action: it fetches one
  allowlisted source, induces a mechanism with `DataResearchPipeline`, and
  registers the mechanism in the network and memory.
- `RemoteDatasetAdapter` is lazy and marked external.  It does not fetch in its
  constructor; `observe()` performs the fetch, so the approval gate runs before
  any request.  `refresh()` invalidates the snapshot.
- `RemoteSourceResolver` maps a question to a source only when the source
  covers the mechanism's inputs and produces its output.  When several sources
  qualify, the one with the fewest extra columns wins, then the name.
  `refresh_all()` invalidates every cached snapshot for the next cycle.
- `ResearchAgenda` adds a `gather_evidence` question when the newest evidence
  is older than `evidence_max_age_seconds`.  The question carries a stable
  `stale_bucket`, not a per-call timestamp, so the queue does not accumulate
  duplicate tasks.
- `Supervisor` runs bounded scheduler cycles, records errors, continues, and
  reports MTTR from a failure to the next successful cycle.  It requires a
  bound (`max_cycles` or `max_seconds`).  `nia/supervise.py` wires the registry,
  resolver, journal, memory, stop file and a 7-day default horizon.
- `transfer_error()` evaluates an existing mechanism on another dataset and
  compares it with a constant baseline, so cross-source transfer is measured
  rather than asserted.
- `retarget_sources()` derives one schema per measured target, so a single
  structured source can yield several mechanisms.  The CLI's default
  `--multi-target` mode attempts every measured column; a target whose only
  admissible model is constant is rejected instead of being registered.
- `load_source_manifest()` loads arbitrary `RemoteSource` declarations from
  JSON.  Adding a domain is a data change, not an engine change; derived
  sources are registered so the resolver can gather evidence for every target.
- The correlation guard is explicit.  A near-perfect correlation is normally
  rejected as possible target leakage; the USGS rating curve is a documented
  physical relation, so its bootstrap raises the threshold to 0.9999 while
  name-based and temporal leakage checks remain active.

Open-world web observation is provided by `nia/web/` (ADR-0010): arbitrary
public HTTPS, no source allowlist, robots.txt, pacing, SSRF rejection and
bounded bytes/content types.  Headless login, paywall bypass and raw-page
archiving remain forbidden.  A validated 7-day uptime run and automated MTTR
reporting from a real deployment remain the next milestone.

### 3.20 Bounded observation layer

`nia/observation/` is the only path that turns an external observation into
research state.  An `ObservationSource` must declare a name, licence, citation,
SHA-256, fetch time and content type; `ObservationSource.from_remote()` copies
them from the allowlisted `RemoteSource` and its `RemoteSnapshot`.
`ObservationPipeline.observe_dataset()` reduces the dataset to a bounded
`Evidence` item (`max_rows`, default 32, plus full summary statistics) before
doing anything else; it never stores the raw dataset.

If an active mechanism covers the schema, the observation is tested with
`falsify_against_data` using `error_scale=std(target)`.  A pass appends the
bounded evidence to the mechanism; a failure appends counter-evidence, a
limitation and a `repair` question.  `novelty_coverage()` measures how much of
the mechanism's declared validity box the observation covers; a mostly
unknown region yields a `gather_evidence` question.

If no mechanism covers the schema, the pipeline runs `DataResearchPipeline`
(observe → validate → split → induce → select → falsify → calibrate).  The
induced mechanism is installed only when holdout falsification passes; a
failure is recorded as an `observation_gap` in tier 3, which `SelfModel`
reports as `unexplained_observation`.  A successful induction yields a
`derive_predictions` question.  `ObservationBatch` isolates one failing source
from the others.  The continuous researcher logs every finding and the
questions the observation suggests, but the agenda remains the single
authority that fills the scheduler queue; contradictions surface through the
mechanism's counter-evidence and the self model.  There is no browser, crawler
or HTML path.

### 3.21 Qualitative mechanisms, quantification and downward specialization

`Mechanism.qualitative_relations` stores `QualitativeRelation` entries with a
sign (`+`, `-`, `0`, `?`), confidence and method.  A non-`?` sign must have a
matching causal edge; duplicate or conflicting relations are rejected.
`generate_falsifying_conditions()` adds a `qualitative_violation` probe for
every directional relation, and the executor treats a violation as a structural
defect.

`nia/discovery/qualitative.py` induces signs from the monotone behaviour of the
target along each input.  The sign is claimed only when one behaviour covers at
least `min_consistency` of comparable pairs; it is explicitly a marginal
monotone association, not an identified causal effect.
`falsify_qualitative_against_data()` checks every sign on a holdout, and
`induce_qualitative_mechanism()` builds a law-less mechanism with validity
ranges and limitations.  The agenda asks `quantify_mechanism` for such a
mechanism; the executor refits a parametric law from fresh observations,
retains only signs still supported by the quantitative law, and installs a new
revision.  The observation layer uses the qualitative path when quantitative
induction fails, so an unexplained phenomenon becomes a falsifiable qualitative
hypothesis instead of a silent archive entry.

### 3.22 Release, security and reproducibility

`SECURITY.md` defines the trust model: data files, remote bodies, manifests and
serialized mechanisms are untrusted; the local operator, Python runtime and
installed NumPy/SciPy are trusted.  The core contains no `eval`, `exec`,
`pickle`, `subprocess` or shell execution.  `RemotePolicy` rejects private,
loopback, link-local, reserved and multicast hosts unless
`allow_private_hosts=True` is explicit, in addition to the HTTPS, redirect,
credential, port, size and content-type controls.  SQL is parameterized and
expressions deserialize through a validated operator set.

`benchmarks/reproduce.py` separates functional reproducibility from timing:
it reruns the deterministic benchmark modules in temporary files, compares the
baseline through `compare_reports`, records the environment and writes
`benchmarks/reproducibility.json`.  `benchmarks/release_check.py` is the
release contract: version consistency, no placeholders, required documents,
baseline/performance, NIA-Bench, law bench, causal bench, reproducibility and
(with `--full`) pytest, pyflakes and `mypy --strict`.  A `v*` tag triggers the
full release job in CI and uploads the report.  `GOVERNANCE.md` and ADR-0007
record the owner licence decision: GPL-3.0-only, with the full text in
`LICENSE` and the project notice in `NOTICE`.

### 3.23 Mechanism evolution

`nia/evolution/` makes the mechanism a genome.  `MechanismGenome` records the
mechanism, generation, parents, origin and mutation log, and exposes a
structural fingerprint and a coarse behaviour descriptor.  The genome is data:
no operator generates or executes Python code.

`MechanismVariator` provides parameter mutation, validity-range mutation,
causal-edge add/remove, law replacement fitted from data, crossover, composition
and abstraction.  Every child is rejected unless `Mechanism.validate()` passes.
Composition is attempted first when a partner complements the parent's inputs,
which makes two-level discovery a guided operator rather than pure luck.

`EvolutionArchive` is a bounded quality-diversity archive: one best mechanism
per behaviour cell, with structural Jaccard novelty.  `EvolutionEngine` uses
tournament selection and elitist survival, and stops on generation, evaluation
or time budget, a stop switch, a resource error or an exhausted branch.  The
selection total is explicit: 30% prediction, 15% complexity, 25% falsification
survival, 15% explanatory depth, 10% validity coverage, 5% novelty.  Prediction
alone cannot win.

`Mechanism.predict()` now checks validity conditions against produced
intermediate values as well as inputs and context, so a composed mechanism can
declare a condition on an internal quantity and have it enforced.

`benchmarks/evolution_bench.py` is a controlled two-level task:
`z = sin(x^2)`, with seeds `u = x^2` and `z = sin(u)`.  The engine composes and
abstracts them into a single law.  This is a first evolutionary increment, not
open-ended self-modification.

### 3.24 Structural experiment design

`nia/experiment/` distinguishes mechanisms, not only parameters.
`predictive_samples()` samples a mechanism's parameter distributions through
its laws; `structural_information_gain()` computes the expected reduction in
entropy over the discrete hypothesis set.  A point where two mechanisms agree
has near-zero structural EIG even when it is optimal for estimating a shared
constant.  `design_discrimination()` ranks candidate points by EIG and reports
standardized disagreement.

`discriminate()` performs sequential discrimination: it designs a point,
obtains an observation through an interventional or historical adapter,
updates the posterior over mechanisms and stops at a target posterior or an
experiment budget.  An observational adapter that cannot supply a nearby row
yields no update; the result never invents an observation.

`search_validity_boundary()` probes a declared validity box empirically,
including points outside it.  Points outside the declared box are reported as
refused, never counted as valid.  The agenda asks `discriminate_mechanisms`
for competing mechanisms with the same output and inputs, and the executor
records the evidence, supports the winner and adds counter-evidence and a
limitation to the loser.  `benchmarks/experiment_bench.py` shows a structural
design needing one experiment where a fixed random sequence needs three.

### 3.25 Coarse-graining, invariants, symmetries and explanation

`nia/core/coarse_grain.py` groups micro columns into macro variables
(`sum`, `mean`, `first`), fits a macro law on the aggregated data and installs
a mechanism with `derived_from` pointing at the micro mechanisms and a higher
`abstraction_level`.  The macro law is a fit, not a proof of emergence; the
limitation is explicit, and a mixed-unit group leaves `unit_map` empty rather
than inventing a unit.

`nia/core/invariants.py` makes invariants and exchange symmetries first-class
mechanism fields.  `Invariant` is a scalar expression with a target and
tolerance; `Symmetry` exchanges two inputs and compares every output.
`discover_linear_invariants()` uses the nullspace of the centred data matrix
and rejects trivial single-column constants.  `discover_symmetries()` tests
candidate input exchanges on the data.  Both serialise with the mechanism and
are checked by `Mechanism.validate()`.

`nia/core/explanation.py` provides contrastive, counterfactual and pathway
explanations.  A contrastive explanation reports one-at-a-time contributions;
if their sum does not match the total change, the interaction is reported.
Counterfactual explanations are explicitly mechanism-level, not identified
SCMs.  `causal_pathways()` enumerates declared causal paths.

`benchmarks/multilevel_bench.py` checks the whole chain: micro `y1=2x1` and
`y2=2x2`, macro `Y=2X`, invariant `y1-2x1=0`, symmetry `x1<->x2`, and a
contrastive explanation attributing the change to `X`.

### 3.26 Grounded observation broker

`nia/observation/broker.py` answers an `ObservationNeed` (domain, target,
inputs, units, minimum rows) by ranking allowlisted structured sources.  The
score combines input coverage, target match and unit match; a source whose
schema target differs is retargeted with `retarget_source`, never fabricated.
Only the top few sources are fetched.

`nia/observation/concepts.py` builds a bounded concept graph from the declared
schema: source, quantity, unit and source edges (`provides`, `has_unit`,
`declared_input_of`).  Unit concepts are source-independent so graphs merge
without conflict; quantity concepts carry the source, role and bounds.

`nia/observation/claims.py` extracts units, ranges, roles and target claims.
`check_claim()` returns `supported`, `refuted`, `untestable` or `declared`.
Metadata claims are explicitly declared, not tested against numeric data; range
claims are tested on observed values; relation claims need a declared expected
sign and sufficient variance.

The broker stores the concept graph and claim report in memory with the
observation SHA-256, reduces evidence to the pipeline's bounded rows and never
stores raw data.  Refuted claims can produce a `gather_evidence` question when
the target mechanism is already in the network.  `benchmarks/observation_bench.py`
checks ranking, bounded evidence, concepts, claims and memory grounding.

### 3.27 Competence self-model and representation change

`nia/metacognition/competence.py` describes a data regime (rows, inputs,
linearity, positivity, target variation, maximum input-target correlation,
missing fraction) and records which operators succeeded or failed in it.
`CompetenceModel` predicts an operator's success by similarity-weighted
Beta-Bernoulli updating.  Similarity is multiplicative across regime features,
so a failure in a very different regime does not erase competence in the
current one.  The recommendation is `exploit`, `uncertain` or `explore`; a
low-confidence prediction asks for exploration, not a claim of competence.

`nia/metacognition/representation.py` diagnoses the current representation as
`adequate`, `ambiguous` or `insufficient`.  An insufficient diagnosis proposes
concrete changes: more rows, missing-measurement repair, interactions, squared
terms, trigonometric templates, a larger parameter budget, another operator or
a new measurement.  `build_derived_data()` materialises interactions/squares
and `rewrite_to_original()` rewrites the fitted expression back to the original
inputs, so the mechanism keeps its external interface.

`nia/metacognition/gaps.py` routes a gap to an action and a
`ResearchQuestion`; an unknown gap becomes `investigate`.  `SelfModel` surfaces
`representation_gap` memory items, the agenda asks
`change_representation`, and the executor changes the representation only when
the refitted model beats the current quality.  Otherwise it records the gap
and returns `blocked`; it never fabricates a law.

`benchmarks/competence_bench.py` checks linear/quadratic/sinusoidal operator
selection, an insufficient diagnosis and the gap route.

### 3.28 Understanding benchmark

`benchmarks/understanding_bench.py` measures understanding rather than
prediction.  It has six tasks: intervention extrapolation under a confounder,
counterfactual correctness, transfer to a shifted input regime, composition of
two laws, calibration of "I do not know" out of distribution, and sample
efficiency.  The mechanism side uses a fitted linear SCM with a known graph,
abduction, the parametric template library, `MechanismNetwork.compose` and
`UnknownDetector`.

The prediction-only baseline is a polynomial least-squares regressor.  It is a
legitimate predictor, but it fails the tasks that require intervention,
abduction, composition, novelty awareness or sample efficiency.  The benchmark
passes only when the mechanism passes all six tasks and the baseline passes at
most one; the score is reported explicitly rather than hidden in a single
prediction metric.

### 3.29 Continuous observability, audit and gap closure

`ContinuousResearcher` records the cycle plan (the agenda's current top
question and its rationale), then every step's hypotheses, formal rejections,
metacognitive assessment and network changes (registration, revision, status,
complexity).  It runs `build_hierarchy()` and
`detect_inconsistencies_across_levels()` every cycle and logs the result.  The
verbose journal is bounded in memory (`max_records`, default 10000) and remains
append-only in the JSONL sidecar.  Network diffs, planned questions, hierarchy
audits and per-cycle falsification outcomes are also written to
`ResearchJournal`, so the audit trail exists even when verbose logging is off.

Forgetting is both scheduled and resource-triggered: when the memory store
reaches 80% of the governor's disk or RAM budget, `summarize_and_forget()` runs
immediately; otherwise it runs every `forget_every_cycles`.  The governor also
gates cycles and branch budgets, and a stop file or signal ends the run after
the current cycle.

The agenda now includes `compress_for_understanding`,
`cross_level_consistency` and `evolve_mechanisms`; the executor installs a
compressed revision, records a level-consistency audit, or runs a bounded
evolution and installs the improved mechanism only when it beats the seed.
Every cycle also runs one aggressive falsification of the best-supported
mechanism unless the scheduler already did so; the evolution lineage records
whether each genome was selected and the formal reason for rejection.
NIA* default weights are understanding-dominant: prediction 0.4, causal 1.8,
transfer 1.5, intervention 1.8, inconsistency 1.8, explanatory depth 1.5, with
a 0.6 prediction discount.  The baseline was regenerated after this change.

The CLI separates one-shot and continuous modes: `--continuous` delegates to
the supervisor, `--status` prints a read-only snapshot, and `--explain`
derives a quantity from deeper principles or reports why no agreeing principle
exists.

### 3.30 Open-world web observation

`nia/web/` is the open-world sensor.  `WebPolicy` defaults to public HTTPS, no
source allowlist, robots.txt, request pacing, byte/content-type limits and
SSRF rejection of loopback/private/link-local hosts.  `WebFetcher` records the
final URL, status, content type, SHA-256 and fetch time.  `WebPage` extracts
title, meta, links, JSON-LD, HTML tables and a bounded text excerpt; the raw
HTML body is never stored.

`WebObserver` starts from explicit seeds, follows links within the configured
depth/breadth, respects same-site policy and produces claims plus a bounded
concept graph.  A per-URL cache (`cache_seconds`, default 300) prevents a
long-running continuous loop from re-fetching the same page every cycle.  `extract_web_claims` emits JSON-LD/meta/table/excerpt claims
with URL and hash provenance; they are candidates, not truth.  Continuous mode
accepts `--web-seed`, `--web-observe-every`, `--web-max-pages`, `--web-depth`,
`--web-cross-site` and `--web-request-delay`, and logs pages/claims/errors to
the verbose journal and `ResearchJournal`.

A prose reader may be added only as a non-core sensor that returns claims for
falsification.  It must not become the reasoning core, and web text must never
be executed or treated as instructions.

### 3.31 Persistent domain research

`nia/domain/` connects open-web observation to mechanism construction.
`DomainSession` records the domain name, mode (`domain_only` or `general`),
seed URLs, mechanisms, open questions, gaps and cross-domain links;
`DomainStore` persists it as a `domain_session` item in tier 2.

`ClaimTableBuilder` extracts numeric HTML tables, preserves headers/units and
requires at least two numeric columns and enough rows.  `KnownLawMatcher`
tries a semantic prior before generic regression: if column names and units
match a reference law (ideal gas, Ohm, Kepler, exponential decay, mass action,
Darcy), that structure is fitted first.  `MechanismInducer` also induces from
claims: prose relations become qualitative mechanisms, and repeated numeric
prose claims become constant measurement candidates.  Every table mechanism
carries summarized evidence with source URL, SHA-256, units and row count.

The inducer rejects identity-like laws (a bare variable, a pure shift, an
identity-scaled variable), reverse duplicate single-input laws, non-finite
boundary laws and models that do not beat the constant BIC.  Web-derived
mechanisms declare no causal edges; a law input is a functional dependence,
not an identified causal effect.

`DomainExplorer.explore_pages()` runs three strategies in order: known-law
matching, numeric tables, and claims/qualitative induction.  If all three
produce no mechanism it records a `strategy_exhausted` gap with the attempts
and writes explicit `next_queries` instead of a bare `no_mechanisms` message.
`ExperimentProposer` then proposes validity probes, mental/counterfactual
questions, structural discrimination points, measurements, qualitative
quantification and targeted search/review queries.  `PrincipleBuilder` looks
for shared structure and exact expression alignment across sessions and
records cross-domain links.  `OpenDomainSession` runs bounded scheduler cycles,
appends proposals, audits the hierarchy and saves the session.

Web-only mechanisms are not promoted to core without an independent source or
measurement; `promote_supported` requires understanding support and the
induced mechanisms carry an explicit limitation.  The CLI exposes
`--enter-domain`, `--resume-domain` and `--domain-status`.

### 3.32 Local browser automation with Selenium

`nia/browser/` is the local rendered-web sensor.  `BrowserPolicy` selects
Chrome or Firefox, headless/headed, optional binary path, page/depth budgets
and a dedicated profile by default.  An existing personal profile is used only
when both `--browser-profile` and `--use-existing-profile` are supplied; the
browser is never attached silently to the owner's cookies and sessions.

`SeleniumBrowser` launches the local browser, opens URLs, returns rendered
HTML/title/final URL and parses search-result pages for Bing (tested default),
DuckDuckGo or Google; redirect URLs are decoded to the target.  Containers use
explicit `--no-sandbox --disable-dev-shm`.  `BrowserObserver` turns search results into a frontier, opens pages,
feeds rendered HTML through the existing `WebPage`/claim/concept extraction,
follows links within depth/breadth and stores only bounded claims/concepts.
It filters non-content URLs (login, cart, privacy, search, tag/category,
binary/media suffixes, social-media hosts) and caps pages per host, so one
site cannot monopolise the budget.  A failed page is recorded in `errors` and
does not abort the remaining frontier.
`--enter-domain` without `--seed` generates queries from the domain name.

Selenium is an optional extra (`.[browser]`).  When it is missing,
`SeleniumBrowser.start()` raises `BrowserUnavailable`; no fake browser is
returned.  Browser output is untrusted and never executed as instructions.

### 3.33 Non-additive invertible SCM

`nia/causal/invertible.py` represents `X = f(parents, U)` with `f` monotone in
the exogenous `U` on `u_bounds`.  `abduct_exact` inverts each equation with a
bracketed root search when every node is observed; `mcmc_abduction` runs a
random-walk Metropolis-Hastings chain when evidence is partial and reports the
acceptance rate and autocorrelation ESS.  `counterfactual_distribution` pushes
the recovered noise through the mutilated model and zeros the intervened
nodes.  `latent_confounder_sensitivity` adds an explicit `__confounder__` node
with strengths `(delta, gamma)` and reports the observational slope, the
interventional effect and their difference.  See ADR-0009.

### 3.34 Weighted conformal prediction and uncertainty decomposition

`nia/metacognition/conformal.py` adds `DensityRatioWeights` (ridge logistic
regression for `p_test(x)/p_calibration(x)`), `WeightedSplitConformal` (the
weighted quantile includes the test weight), `CovariateShiftConformal` and
`MechanismConformal` (a finite-sample interval around an executable
mechanism).  `decompose_predictive_variance` splits `g^T C g` (epistemic) from
residual noise (aleatoric); `decompose_ensemble` splits between-model and
within-model variance.  `ParametricModel.predictive_components` and the
data-only pipeline use these components directly.

### 3.35 Mass-action grammar, polynomial invariants and robust derivatives

`fit_mass_action` searches `rate = k * Π c_i^{n_i}` with non-negative integer
orders and is included in `parametric_regression` for multi-reactant systems;
`classify_form` labels the result `mass_action`.  `discover_polynomial_invariants`
searches the nullspace of a centred monomial library and recovers invariants
such as `x^2 + v^2 = const`.  `local_polynomial_derivative` fits a low-order
polynomial in a short window and reads its first derivative, handling
non-uniform time spacing; SINDy selects it with
`derivative_method="local_polynomial"`.

### 3.36 Chemistry reference domain

`nia/domains/chemistry.py` adds `MassActionDomain`, a bimolecular elementary
reaction `rate = k [A][B]` with concentration and second-order rate units.  It
overrides the environment generator to vary the two reactant widths in
opposite directions, which prevents a single-reactant regression from looking
invariant by accident.  The domain runs through the same closed research loop
as `ideal_gas` and `electrical` and is exposed as
`python -m nia --domain chemical_kinetics`.

### 3.37 New agenda questions and the mechanism lifecycle

`ResearchAgenda` adds three deterministic questions with real executor
handlers: `probe_validity_boundary` (empirically narrows a declared range),
`resolve_level_conflict` (records a concrete cross-level disagreement as
counter-evidence) and `merge_mechanisms` (merges two connected active
mechanisms).  `Mechanism.diff` returns a structured difference and
`Mechanism.merge` refuses every silent conflict.  `MemoryStore.propagate_confidence`
links evidence as `supports`/`contradicts` and changes salience;
`MechanismNetwork.propagate_confidence` decays the update through dependents.

### 3.38 Independent external evaluation

`benchmarks/external_bench.py` evaluates the bounded grammar on held-out splits
of the bundled real measurements.  It compares against a training-mean
baseline and an OLS baseline, reports conformal coverage and holdout
falsification, and writes `external_bench.json`.  `trees` must pass every
criterion; `airfoil` is allowed to fail the grammar but must still beat the
constant baseline and say so.  `external_baseline.json` holds the committed
thresholds and the gate runs inside `release_check`.

### 3.39 Prose as a non-core sensor

`nia/web/prose.py` is a deterministic sensor over the bounded text excerpt of
a page.  It extracts explicit `quantity ... value unit` statements and emits
`Claim` records with `candidate=True`, confidence 0.3 and a bounded unit
vocabulary.  The prose claim is never installed as a mechanism, never executed
and never treated as truth; the mechanism engine must test or falsify it like
any other web claim.

### 3.40 The eight-step understanding gate

`nia/metacognition/understanding_assessment.py` defines the executable
`UnderstandingGate`.  A mechanism is `understood` only when all eight steps are
evidenced:

1. `hypothesis` — competing hypotheses are compared with scores/posterior and
   a selected/rejected hypothesis;
2. `mechanism` — the mechanism is valid, has laws, validity conditions and
   causal/qualitative/derived structure;
3. `explanation` — at least one supported prediction and non-zero explanatory
   depth;
4. `novel_prediction` — a supported prediction was tested on evidence that is
   not the training/induction record;
5. `independent_test` — external, independent or genuinely cross-source
   evidence.  A simulated intervention or same-source transfer does not count;
6. `alternatives` — alternatives were compared or discriminated, not merely
   listed;
7. `reasoning_audit` — at least three detailed steps, assumptions, conclusion,
   failure conditions and evidence references;
8. `epistemic_status` — all previous steps hold and no refutation is recorded.

The result is `understood`, `not_understood` or `refuted`; `not_understood` is
the honest "I do not understand" state.  `support_score` is a support measure,
not understanding.  `promote_supported()` and `promote_to_core()` require the
gate by default.  The research loop records the hypothesis, verification
prediction, intervention, transfer and reasoning-trace evidence, then promotes
only after `evaluate()`.  The gate rejects circular confirmation, apparent
interventions, formal alternatives, empty reasoning traces and same-source
transfer.  A synthetic simulation is not independent evidence, so the
ideal-gas loop remains `not_understood`.  `nia.status` and the supervisor
report understood, not-understood and refuted counts per mechanism.  See
ADR-0013.


## 4. Quality gates

Phase 0 locks the core with executable gates, not declarations:

- **CI** (`.github/workflows/ci.yml`) runs pytest, pyflakes and mypy on Python
  3.11, 3.12 and 3.13, then NIA-Bench, the baseline drift check and the p95
  performance check.
- **Typing** is `mypy --strict` for `nia/` and `benchmarks/`; the configuration
  lives in `pyproject.toml`.
- **Property tests** (`tests/test_properties.py`) cover mechanism round-trips,
  exact counterfactual interventions, distribution serialisation and
  d-separation on canonical motifs.
- **Baseline** (`benchmarks/run.py` → `benchmarks/baseline.json`) records
  deterministic functional metrics plus timing samples for the research loop,
  symbolic regression, memory search, pendulum fitting and both real-data
  pipelines.  `python -m benchmarks.run --check` compares the functional
  metrics with the committed baseline and fails on drift.
  `benchmarks/budgets.json` commits an explicit p95 ceiling per workload
  (`max(1 s, 3 x reference p95)`); `--check-performance` fails when a measured
  p95 crosses its ceiling.  This is the numeric form of the latency trigger,
  not a latency SLO: it guards against pathological regressions and its breach
  opens the ADR-0005 review for compiled kernels.
- **Profiling** (`benchmarks/profile.py` → `benchmarks/PROFILING.md`) records
  the current hot paths.
- **NIA-Bench** (`benchmarks/nia_bench.py` → `benchmarks/nia_bench.json`) runs
  eleven reproducible tasks: prediction, causal adjustment, intervention,
  calibration, transfer, exploration, mechanism compression, cross-domain
  role transfer, a real-data slice, the five-law suite and the Phase 3 causal
  suite.  It reports `understanding_pass_rate` separately
  from measurement tasks.  A failing task makes the command exit non-zero.
- **Law bench** (`benchmarks/law_bench.py` → `benchmarks/law_bench.json`) checks
  ideal gas, Ohm, Kepler, exponential decay and SINDy pendulum discovery.
- **Causal bench** (`benchmarks/causal_bench.py` → `benchmarks/causal_bench.json`)
  checks nonlinear intervention/counterfactual error, the non-additive
  invertible counterfactual, front-door/IV identification and estimation, and
  sensitivity bounds.
- **External bench** (`benchmarks/external_bench.py` →
  `benchmarks/external_bench.json`) evaluates held-out splits of the bundled
  real measurements against constant and OLS baselines, reports conformal
  coverage and holdout falsification, and checks the committed thresholds in
  `benchmarks/external_baseline.json`.  It is part of `release_check`.
- **ADR-0001** (`docs/adr/ADR-0001-baseline.md`) records the reference runtime
  and the measured triggers that justify any later migration.

No phase is considered complete until these gates are green on the supported
Python matrix.
