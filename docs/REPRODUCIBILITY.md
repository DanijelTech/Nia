# Reproducibility

NIA separates **functional reproducibility** (enforced) from **timing
reproduction** (recorded, machine dependent).

## What is deterministic

For a fixed seed, these are deterministic contracts:

- `benchmarks/baseline.json` functional metrics (research loops, symbolic
  regression, memory search, pendulum fit, real-data pipelines),
- `benchmarks/nia_bench.json` task outcomes and metrics,
- `benchmarks/law_bench.json` law tasks,
- `benchmarks/causal_bench.json` causal tasks,
- `benchmarks/external_bench.json` independent real-data tasks and
  `benchmarks/external_baseline.json` committed thresholds,
- `benchmarks/reproducibility.json` functional digests and environment.

Wall-clock timings (`timing`, `all_seconds`, `median_seconds`, `p95_seconds`,
...) are recorded but excluded from functional digests.

## Commands

```bash
python -m pip install -e ".[test]"

# Full deterministic benchmark contract and p95 budgets
python -m benchmarks.run --check --check-performance

# Task suites
python -m benchmarks.nia_bench --output /tmp/nia_bench.json
python -m benchmarks.law_bench --output /tmp/law_bench.json
python -m benchmarks.causal_bench --output /tmp/causal_bench.json
python -m benchmarks.external_bench --check \
  --output /tmp/external_bench.json

# Reproduce functional content and compare with the committed baseline
python -m benchmarks.reproduce --check

# Write an auditable manifest (environment + functional digests)
python -m benchmarks.reproduce --output benchmarks/reproducibility.json

# Full release gate (adds pytest, pyflakes, mypy)
python -m benchmarks.release_check --full
```

`benchmarks.reproduce --check` runs the benchmark modules in temporary files
and never rewrites the committed artefacts.  `benchmarks.release_check --full`
writes `benchmarks/release_report.json` (or `--output`).

## Environment

The committed reference environment is:

- Python 3.11, 3.12 and 3.13 in CI,
- NumPy and SciPy from `pyproject.toml` ranges,
- Linux x86_64 on the CI runner,
- seed `0`, repeats `3` for the baseline.

`benchmarks/reproducibility.json` records the exact Python, platform, NumPy,
SciPy, NIA and git commit used to generate the manifest.  The manifest is
generated from the code commit and committed immediately afterwards, so the
`git_commit` field names the code commit that was measured; the commit that
adds the manifest only adds the report and does not change the measured code.  A different BLAS or
Python version may change the last floating-point digits; the baseline check
uses `compare_reports` with a relative tolerance, not a bitwise hash.  The
digests are an audit trail, not a cross-platform equality claim.

## Expected result

At the 1.0.0 commit:

- `benchmarks.run --check` passes,
- `benchmarks.run --check-performance` passes,
- NIA-Bench 11/11, law bench 5/5, causal bench 8/8,
- `benchmarks.reproduce --check` prints `reproducibility check passed`,
- `benchmarks.release_check --full` prints `release gates passed`.

## Independent reproduction

A third party can reproduce the functional result from a clean clone:

```bash
git clone https://github.com/DanijelTech/Nia.git
cd Nia
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m benchmarks.release_check --full
```

No network access is required for the benchmark and release gates.  Remote
sources are used only by `nia.supervise` / `--continuous` with explicit
`--allow-external`.
