# NIA — Native Intelligence Architecture

NIA is a mechanism-based, causal, self-verifying reasoning engine. It is not a
language model and it does not predict the next token. Its atomic unit of
knowledge is an executable **mechanism**: entities, relations, laws, causal
edges, validity conditions, falsifiable predictions, evidence, parameter
uncertainty and known limitations. The system induces mechanisms from
observations, tests them across environments, tries to falsify them, and
selects between competing mechanisms with an explicit objective.

The design follows one rule above all others: **understand, do not memorise**.
A mechanism must be able to predict under changed conditions, support
interventions and counterfactuals, and expose where it is invalid. A model
that only reproduces the data it was fitted to is rejected.

## What is implemented

This repository is a complete, runnable Python implementation of the core NIA
architecture. Every module below contains real algorithms with tests; there
are no placeholders, stubs or simulated results.

| Capability (vision §4) | Implementation |
| --- | --- |
| 4.1 Law and invariance detection | `nia/discovery/invariance.py`, `nia/discovery/symbolic.py`, `nia/core/network.py` |
| 4.2 Causal reasoning | `nia/causal/graph.py` (d-separation, backdoor sets), `nia/causal/scm.py` (do-calculus, counterfactuals), `nia/causal/discovery.py` (PC) |
| 4.3 Universal principles | `nia/core/network.py` (`find_shared_structure`, causal motifs), `nia/discovery/symbolic.py` (`classify_form`) |
| 4.4 Internal models and simulation | `nia/core/mechanism.py`, `nia/models/dynamical.py` (RK4 ODEs, fitting) |
| 4.5 Autonomous discovery | `nia/research/loop.py`, `nia/research/falsification.py` |
| 4.6 Metacognition and unknown detection | `nia/metacognition/` (calibration, conformal prediction, novelty, conflict) |
| 4.7 Cross-domain linking | `nia/core/network.py` (`cross_domain_links`), `nia/domains/` |

## Installation

Requirements: Python 3.11+, NumPy, SciPy.

```bash
pip install -e .
# or simply:
pip install numpy scipy pytest
```

## Quick start

Run the closed research loop on the ideal-gas reference domain:

```bash
python -m nia --domain ideal_gas
```

Emit the full auditable report as JSON:

```bash
python -m nia --domain electrical --json
```

Use the library directly:

```python
import numpy as np
from nia.domains import IdealGasDomain
from nia.research import ResearchLoop

result = ResearchLoop(IdealGasDomain(), rng=np.random.default_rng(0)).run()
print(result.discovered_mechanism.description)
print(result.objective.terms.as_dict())
```

The loop discovers `P = k·T/V`, recovers `k ≈ 8.314`, passes active
falsification, transfers to a shifted environment, recognises the same
`ratio_law` structure in Ohm's law, and reports all eight NIA* objective
terms.

## Architecture

```
nia/
  expression.py        serialisable symbolic expression language
  uncertainty.py       Gaussian / empirical distributions, credible intervals
  numerics/            linear algebra, partial correlation, entropy
  core/                Evidence, Mechanism, MechanismNetwork
  causal/              CausalGraph, LinearGaussianSCM, PC discovery
  discovery/           invariant causal prediction, symbolic regression
  models/              Bayesian linear regression, expression-based ODEs
  exploration/         hypothesis sets, Bayesian comparison, active design
  metacognition/       calibration, conformal prediction, novelty, conflict
  consistency/         cross-mechanism claim and prediction checking
  memory/              four-tier SQLite store with retrieval and promotion
  optimize/            the NIA* objective and all eight error terms
  research/            falsification and the closed research loop
  domains/             ideal gas, Ohm's law, pendulum reference domains
  __main__.py          CLI entry point
```

### The mechanism

`nia/core/mechanism.py` implements the twelve-part knowledge unit from the
vision: entities, properties, relations, executable laws, causal edges,
mathematical description, initial and boundary conditions, validity
conditions, falsifiable predictions, evidence, uncertainty and limitations.
Laws are serialisable expression trees, so a mechanism survives a round-trip
through memory and remains executable.

`Mechanism.predict()` evaluates laws in dependency order, checks validity
conditions, and can operate in strict mode where an out-of-validity call
raises instead of returning a flagged result. `derive_predictions()` turns
point predictions into interval predictions by propagating parameter
uncertainty through finite differences.

### Causal layer

`nia/causal/graph.py` provides d-separation by moralisation of the ancestral
graph, descendant sets and backdoor adjustment-set search. `nia/causal/scm.py`
provides a linear-Gaussian structural causal model with exact interventions
(`do`), exact counterfactual distributions (abduction → action → prediction)
and analytic total causal effects. `nia/causal/discovery.py` implements the PC
algorithm with Fisher-z partial-correlation tests and Meek orientation rules;
it returns a partially directed graph and never invents directions the data
cannot identify.

### Discovery

`nia/discovery/invariance.py` implements Invariant Causal Prediction: it
searches for predictor subsets whose regression coefficients and residual
variance are stable across environments. It reports the intersection of all
invariant sets as the estimated causal parents, and it does not hide the
empty or weakly predictive sets. `nia/discovery/symbolic.py` performs
symbolic regression over a bounded grammar, fits the multiplicative constant
in closed form, and selects by BIC. It returns a serialisable expression that
is embedded directly in a mechanism law.

### Models

`nia/models/bayesian.py` is a conjugate Bayesian linear regression with an
explicit aleatoric/epistemic decomposition and a marginal likelihood for model
comparison. `nia/models/dynamical.py` represents continuous-time mechanisms as
expression-based ODEs, integrates them with RK4 substepping, and fits
parameters by bounded nonlinear least squares with Jacobian-derived
uncertainty.

### Exploration and metacognition

`nia/exploration/active.py` computes expected information gain by Monte-Carlo
mutual information (Gaussian hypotheses), exact discrete entropy (finite
outcomes) and closed-form Gaussian design (linear models). `nia/metacognition/`
measures calibration (ECE and empirical coverage), provides split conformal
prediction with finite-sample coverage, flags out-of-distribution inputs with
a Mahalanobis detector, separates epistemic from aleatoric uncertainty, and
detects unresolved competing explanations.

### Memory

`nia/memory/store.py` is a SQLite-backed four-tier store:

1. **core** — validated general principles,
2. **specialized** — domain mechanisms,
3. **working** — active hypotheses and research state,
4. **evidence** — measurements and provenance.

Retrieval is IDF-weighted lexical matching with salience and recency priors.
The store supports promotion (working → specialized → core), working-memory
capacity eviction, exact deduplication with a preserved `supersedes` link, and
provenance closure over the link graph.

## The closed research loop

`nia/research/loop.py` executes the eight-stage process from vision §6, with
an explicit invariance test between hypothesis generation and planning and a
final objective evaluation:

1. **observe** — collect training data, a holdout set and several shifted
   environments; store the evidence in tier 4.
2. **analyze** — run linear and log-linear ICP and a PC skeleton; report
   candidate predictors honestly, including when ICP is inconclusive.
3. **hypothesize** — induce competing symbolic laws by BIC and form a
   Bayesian hypothesis set.
4. **test invariance** — hold the leading functional form fixed and refit its
   constant in every environment; a causal law must keep that constant.
5. **plan** — choose the experiment with maximal expected information gain
   over the competing hypotheses.
6. **verify** — run the experiment, update the posterior, and check the
   predicted interval against the observed replicates.
7. **critique** — actively falsify the provisional mechanism by random
   search plus local hill-climbing over the validity region, and check the
   holdout set.
8. **update** — attach evidence, validate, add to the mechanism network,
   store in working memory, promote when evidence-backed, and check
   consistency against an independent reference claim.
9. **generalize** — measure transfer error on a shifted environment and find
   shared structure with mechanisms from other domains.
10. **evaluate** — compute every term of the NIA* objective and the
    metacognitive status distribution.

Ground truth is used only for scoring and falsification, never for fitting.

## The NIA* objective

```
NIA* = argmin_M [ L(M) + αE_p + βE_c + γE_t + δE_i + εE_k + ζE_u + ηE_r ]
```

| Term | Meaning | Implementation |
| --- | --- | --- |
| `L(M)` | model complexity | `Mechanism.complexity()` |
| `E_p` | prediction error | normalised RMSE on held-out data |
| `E_c` | causal error | normalised structural Hamming distance |
| `E_t` | transfer error | normalised RMSE on a shifted environment |
| `E_i` | intervention/counterfactual error | interventional mean discrepancy |
| `E_k` | inconsistency | `ConsistencyReport.penalty()` |
| `E_u` | uncertainty miscalibration | `CalibrationReport.ece` |
| `E_r` | exploration inefficiency | normalised posterior entropy after verification |

Weights are configurable through `ObjectiveWeights`. Every term is computed
from a concrete evaluation; `evaluate_model()` raises if a required input is
missing rather than silently substituting zero.

## Reference domains

- `IdealGasDomain` — `P = k·T/V` with additive noise and shifted
  environments.
- `OhmDomain` — `I = V/R`, structurally the same `ratio_law`.
- `PendulumDomain` — nonlinear ODE `θ'' = -(g/L)sin θ - c θ'`.

The first two are tabular and drive the research loop. The pendulum exercises
the dynamical model and parameter fitting. The reference domains are synthetic
by design: they provide ground truth so that the learner's claims can be
scored, which would be impossible on real data without an oracle.

## Testing

```bash
python -m pytest -q
```

The suite covers every layer: numerical primitives, expressions,
distributions, mechanisms, the mechanism network, d-separation, SCM
interventions and counterfactuals, PC discovery, ICP, symbolic regression,
Bayesian regression, ODE fitting, active design, calibration, conformal
prediction, novelty detection, consistency checking, memory persistence and
promotion, the objective, and the full research loop on two domains.

## Known limitations

The vision requires NIA to know the limits of its own understanding. The
implementation therefore states its limits explicitly instead of presenting
approximations as certainty:

- **Symbolic grammar.** Induction searches expressions up to a configurable
  node budget with a single multiplicative constant. It cannot discover
  arbitrary multi-parameter closed forms such as `a·sin(b·x)`.
- **PC discovery.** Conditional-independence tests use Fisher-z partial
  correlations, which assume linear-Gaussian dependence. PC returns a
  partially directed graph; directions that the data cannot identify remain
  undirected.
- **ICP.** Invariant Causal Prediction is a linear/log-linear coefficient and
  variance test. Under model misspecification or low power it can be
  inconclusive; the research loop reports this and falls back to PC
  associations as *candidate* parents, which are then tested by intervention.
- **Causal models.** `LinearGaussianSCM` gives exact interventions and
  counterfactuals only for linear-Gaussian mechanisms. Functional mechanisms
  support `do`-style clamping, but nonlinear counterfactual identification is
  not exact.
- **Dynamical fitting.** ODE parameter estimation is local nonlinear least
  squares; there is no global-optimum guarantee.
- **Memory retrieval.** Retrieval is lexical (IDF-weighted) rather than dense
  semantic embedding. It is deliberately inspectable, but weaker on paraphrase.
- **Data ingestion.** The system currently operates on tabular data and the
  synthetic reference domains. It does not yet ingest external scientific
  corpora or run physical experiments.
- **Meaning of "understanding".** NIA's claim is operational: it builds
  executable, falsifiable, intervention-supporting models. It does not claim
  consciousness, sentience or general intelligence.
- **Resources.** The 32 GB RAM / 5 TB disk / 4 GB VRAM targets are design
  constraints; the current implementation is CPU-only and small-scale.

## Extending NIA

- **New domain:** subclass `TabularDomain` (`nia/domains/base.py`), provide
  `_true()` and `ground_truth_mechanism()`, then run `ResearchLoop(domain)`.
- **New law form:** add a constructor or expression pattern and a `form` tag;
  `classify_form()` in `nia/discovery/symbolic.py` maps structures to tags used
  for cross-domain analogy.
- **New memory policy:** add a method to `MemoryStore` that reads and writes
  `items`/`links`; keep promotion and provenance explicit.
- **New objective term:** add a field to `ObjectiveTerms` and a weight to
  `ObjectiveWeights`, compute it from a concrete evaluation, and document it
  here.

## Status

The core architecture is implemented and tested end to end. The system
discovers the ideal-gas and Ohm laws, recovers their constants, survives
active falsification, transfers across environments, links the shared
`ratio_law` structure, and reports calibrated uncertainty. The next stage is
integrating real experimental or observational datasets and richer
multi-parameter law grammars; those are extensions, not missing pieces of the
current pipeline.
