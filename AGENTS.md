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

## Setup and commands

```bash
pip install numpy scipy pytest      # runtime + test dependencies
python -m pytest -q                 # full test suite
python -m nia --domain ideal_gas    # run the closed research loop
python -m nia --domain electrical --json
pip install -e .                    # optional: install the `nia` console script
```

Python 3.11+ is required (uses `X | None` type syntax and modern dataclasses).

## Layout

- `nia/expression.py` — serialisable expression trees (the only representation
  of laws; never persist Python callables).
- `nia/uncertainty.py` — `Gaussian`, `Empirical`, credible intervals.
- `nia/numerics/` — `linalg.py` (safe solve, PSD, Mahalanobis) and `stats.py`
  (covariance, partial correlation, Fisher-z).
- `nia/core/` — `Evidence`, `Mechanism`, `Law`, `Prediction`, `MechanismNetwork`.
- `nia/causal/` — `CausalGraph` (d-separation, backdoor sets), `LinearGaussianSCM`
  (do, counterfactuals), `pc_algorithm`.
- `nia/discovery/` — `invariant_causal_prediction`, `symbolic_regression`,
  `refit_symbolic_model`, `classify_form`.
- `nia/models/` — `BayesianLinearRegression`, `ODEModel`.
- `nia/exploration/` — `HypothesisSet`, expected information gain, design.
- `nia/metacognition/` — calibration, conformal prediction, novelty, conflict.
- `nia/consistency/` — claim and prediction agreement checks.
- `nia/memory/` — SQLite four-tier store.
- `nia/optimize/` — NIA* objective and component metrics.
- `nia/research/` — falsification and the closed research loop.
- `nia/domains/` — reference domains (`ideal_gas`, `electrical`, `pendulum`).
- `tests/` — one test module per layer.

## Non-negotiable invariants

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

## Conventions

- Use type hints and `@dataclass` where natural.
- Runtime dependencies are limited to NumPy and SciPy; tests use pytest.
- Keep functions focused; prefer explicit control flow over cleverness.
- Comments explain non-obvious invariants only; do not narrate the diff.
- New public API must be exported from the relevant `__init__.py` and covered
  by a test.

## Gotchas

- `Mechanism.predict()` evaluates only `kind="algebraic"` laws, in dependency
  order. Differential laws are executed by `ODEModel`.
- `Mechanism._run_laws()` accepts temporary parameter overrides; use it for
  finite-difference sensitivity instead of mutating `Law.params`.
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

## How to extend

### Add a reference domain

1. Subclass `TabularDomain` in `nia/domains/`.
2. Implement `_true(inputs)` and `ground_truth_mechanism()`.
3. Export it from `nia/domains/__init__.py`.
4. Add a test in `tests/test_domains.py` and, if it should run the full loop,
   in `tests/test_research_loop.py`.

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
| core mechanism/network | `tests/test_mechanism.py`, `tests/test_network.py` |
| causal graph/SCM/PC | `tests/test_causal.py` |
| ICP/symbolic | `tests/test_discovery.py` |
| models | `tests/test_models.py` |
| exploration | `tests/test_exploration.py` |
| metacognition | `tests/test_metacognition.py` |
| consistency | `tests/test_consistency.py` |
| memory | `tests/test_memory.py` |
| objective | `tests/test_objective.py` |
| research loop | `tests/test_research_loop.py` |
| domains | `tests/test_domains.py` |
