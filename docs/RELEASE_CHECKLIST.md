# Release checklist - NIA 1.0.0

A release is a reviewed, reproducible snapshot.  Do not tag or publish until
every blocking item is checked.  The owner licence decision is recorded below.

## 1. Owner decisions

- [x] Licence chosen: **GPL-3.0-only** (owner decision, ADR-0007).
- [x] Full `LICENSE` text added (official GPL-3.0, 29 June 2007).
- [x] `NOTICE` added with copyright and GPL notice.
- [x] `pyproject.toml` contains `license = { text = "GPL-3.0-only" }` and the
      GPLv3 classifier.
- [x] ADR-0007 status updated to `accepted`.
- [x] Release authority confirmed in `GOVERNANCE.md`.

## 2. Version and content

- [x] `pyproject.toml` version is `1.0.0`.
- [x] `nia.__version__` is `1.0.0`.
- [x] `CHANGELOG.md` has a `[1.0.0]` section.
- [x] `docs/RELEASE_NOTES_v1.0.md` is final.
- [x] `README.md`, `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT_PLAN.md`,
      `AGENTS.md`, `docs/PRODUCTION.md` match the code.
- [x] No `TODO`, `FIXME`, `XXX` or `NotImplementedError` in `nia/`.

## 3. Security

- [x] `SECURITY.md` is current.
- [x] `GOVERNANCE.md` is current.
- [x] `python -m pytest -q tests/test_security.py` passes.
- [x] No `eval`, `exec`, `pickle`, `subprocess` or shell execution in `nia/`.
- [x] Remote policy rejects private/loopback hosts unless explicitly opted in.
- [x] No open high-severity security advisory.

## 4. Quality gates

Run from a clean environment:

```bash
python -m pip install -e ".[test]"
python -m benchmarks.release_check --full
```

- [x] `pytest` passes.
- [x] `pyflakes nia tests benchmarks` passes.
- [x] `mypy nia benchmarks` passes.
- [x] `benchmarks.run --check --check-performance` passes.
- [x] NIA-Bench 11/11.
- [x] law bench 5/5.
- [x] causal bench 8/8.
- [x] external bench: `trees` passes; `airfoil` is reported honestly and
  beats the constant baseline.
- [x] `benchmarks.reproduce --check` passes.
- [x] `benchmarks/release_report.json` has `"passed": true`.

## 5. Reproducibility

- [x] `benchmarks/reproducibility.json` is regenerated from the release commit.
- [x] Its `git_commit` equals the code commit that was measured; the manifest
      commit only adds the report and does not change the measured code.
- [x] A second clean run produces the same functional digests (timings may
      differ).
- [x] `docs/REPRODUCIBILITY.md` commands work from a clean clone.

## 6. Tag and release

- [ ] Commit is on `main` and CI is green on 3.11, 3.12 and 3.13.
- [x] Annotated tag created:
      `git tag -s v1.0.0 -m "NIA 1.0.0"`.
- [x] Tag pushed: `git push origin v1.0.0`.
- [ ] GitHub Release created from `docs/RELEASE_NOTES_v1.0.md`.
- [ ] `release_report.json` and `reproducibility.json` attached or linked.
- [ ] `CITATION.cff` version matches the tag.

## 7. Post-release

- [ ] Install from the tag in a fresh environment:
      `python -m pip install "git+https://github.com/DanijelTech/Nia.git@v1.0.0"`.
- [ ] `python -m nia --domain ideal_gas` runs.
- [ ] `python -m nia.status --help` runs.
- [ ] `python -m benchmarks.release_check --static-only` passes.
- [ ] Release notes and changelog are linked from the README.

## Sign-off

| Role | Name | Date | Signature |
| --- | --- | --- | --- |
| Owner |  |  |  |
| Maintainer |  |  |  |
| Reviewer |  |  |  |
