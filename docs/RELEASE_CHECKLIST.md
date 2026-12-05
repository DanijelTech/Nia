# Release checklist - NIA 1.0.0

A release is a reviewed, reproducible snapshot.  Do not tag or publish until
every blocking item is checked.  The owner licence decision is a blocking item
for formal distribution.

## 1. Owner decisions (blocking for formal distribution)

- [ ] Licence chosen and full `LICENSE` added (see ADR-0007).
- [ ] `pyproject.toml` contains the chosen licence.
- [ ] ADR-0007 status updated to `accepted`.
- [ ] Release authority confirmed in `GOVERNANCE.md`.

Until the licence is added, `v1.0.0` may be used only as a code snapshot for
review and testing; it is not a grant of distribution rights.

## 2. Version and content

- [ ] `pyproject.toml` version is `1.0.0`.
- [ ] `nia.__version__` is `1.0.0`.
- [ ] `CHANGELOG.md` has a `[1.0.0]` section.
- [ ] `docs/RELEASE_NOTES_v1.0.md` is final.
- [ ] `README.md`, `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT_PLAN.md`,
      `AGENTS.md`, `docs/PRODUCTION.md` match the code.
- [ ] No `TODO`, `FIXME`, `XXX` or `NotImplementedError` in `nia/`.

## 3. Security

- [ ] `SECURITY.md` is current.
- [ ] `GOVERNANCE.md` is current.
- [ ] `python -m pytest -q tests/test_security.py` passes.
- [ ] No `eval`, `exec`, `pickle`, `subprocess` or shell execution in `nia/`.
- [ ] Remote policy rejects private/loopback hosts unless explicitly opted in.
- [ ] No open high-severity security advisory.

## 4. Quality gates

Run from a clean environment:

```bash
python -m pip install -e ".[test]"
python -m benchmarks.release_check --full
```

- [ ] `pytest` passes.
- [ ] `pyflakes nia tests benchmarks` passes.
- [ ] `mypy nia benchmarks` passes.
- [ ] `benchmarks.run --check --check-performance` passes.
- [ ] NIA-Bench 11/11.
- [ ] law bench 5/5.
- [ ] causal bench 7/7.
- [ ] `benchmarks.reproduce --check` passes.
- [ ] `benchmarks/release_report.json` has `"passed": true`.

## 5. Reproducibility

- [ ] `benchmarks/reproducibility.json` is regenerated from the release commit.
- [ ] Its `git_commit` equals the code commit that was measured; the manifest
      commit only adds the report and does not change the measured code.
- [ ] A second clean run produces the same functional digests (timings may
      differ).
- [ ] `docs/REPRODUCIBILITY.md` commands work from a clean clone.

## 6. Tag and release

- [ ] Commit is on `main` and CI is green on 3.11, 3.12 and 3.13.
- [ ] Annotated tag created:
      `git tag -s v1.0.0 -m "NIA 1.0.0"`.
- [ ] Tag pushed: `git push origin v1.0.0`.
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
