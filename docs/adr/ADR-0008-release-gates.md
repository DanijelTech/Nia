# ADR-0008: Reproducible release gates for NIA 1.0

**Status:** accepted
**Date:** 2026-12-05
**Deciders:** maintainers

## Context

The project has deterministic functional benchmarks, a committed baseline, p95
budgets, NIA-Bench, law bench and causal bench.  Release 1.0 needs a single
machine-checkable gate that proves the repository is in the state described by
its documentation, and a reproducibility artefact that records the environment
and the functional content of the benchmark results.

Wall-clock timings are machine dependent.  Bitwise equality across Python and
BLAS versions is not guaranteed.  A release gate must therefore separate
functional reproducibility (which is enforced) from timing variation (which is
recorded and bounded by budgets).

## Decision

1. `benchmarks/reproduce.py` reruns the deterministic benchmark modules in
   temporary files, compares the baseline functional contract with
   `benchmarks.run.compare_reports`, records the environment and writes
   `benchmarks/reproducibility.json`.  `--check` fails on baseline drift or a
   failing benchmark module and never rewrites committed artefacts.
2. `benchmarks/release_check.py` is the release gate.  It checks version
   consistency, absence of placeholders, required release documents, the
   baseline/performance contract, NIA-Bench, law bench, causal bench and
   reproducibility.  `--full` adds pytest, pyflakes and `mypy --strict`.
3. CI runs the static release gates on every push and the full release gate on
   a `v*` tag; the release report is uploaded as a workflow artefact.
4. `docs/RELEASE_CHECKLIST.md` records the human steps: owner licence decision,
   version bump, changelog, tag, release notes and post-release installation
   check.
5. Functional metrics are the contract; timings are reported but never used as
   a bitwise reproducibility criterion.

## Consequences

- A release cannot be tagged with a version mismatch, missing document,
  placeholder, benchmark drift or a failing static gate.
- The reproducibility artefact is auditable but not a promise of identical
  timings on every machine.
- The owner licence decision remains a separate blocking step for formal
  distribution, as recorded in ADR-0007.
