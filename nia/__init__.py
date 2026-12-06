"""NIA - Native Intelligence Architecture.

A mechanism-based, causal, self-verifying reasoning engine.  The package is
organised so that every architectural claim in the project vision maps to an
executable component:

* :mod:`nia.core`          - mechanisms, evidence, mechanism network
* :mod:`nia.causal`        - linear, nonlinear and non-additive invertible SCMs, interventions, counterfactuals, identification, discovery
* :mod:`nia.discovery`     - invariance, symbolic/parametric/mass-action regression, units, SINDy
* :mod:`nia.models`        - Bayesian linear and ODE dynamical models
* :mod:`nia.exploration`   - hypotheses and active experiment design
* :mod:`nia.metacognition` - calibration, covariate-shift conformal prediction, novelty, uncertainty decomposition
* :mod:`nia.consistency`   - cross-mechanism consistency checking
* :mod:`nia.memory`        - four-tier persistent memory
* :mod:`nia.optimize`      - the NIA* model-selection objective
* :mod:`nia.research`      - falsification, the closed research loop and the next-question agenda
* :mod:`nia.evolution`     - mechanism genome, variation, selection and lineage
* :mod:`nia.experiment`    - structural EIG, discrimination and validity boundaries
* :mod:`nia.domains`       - concrete, runnable reference domains (including chemistry and geology)
* :mod:`nia.data`          - real-data ingestion, leakage checks and the
  data-only research pipeline
* :mod:`nia.resources`     - executable RAM/disk/VRAM budgets
"""

__version__ = "1.0.0"
