# Security policy

## Supported versions

Security fixes are applied to the current `1.0.x` line.  Older development
snapshots (`0.x`) are not supported.

## Reporting a vulnerability

Report vulnerabilities through the repository's **GitHub Security Advisories**
(Security -> Advisories -> Report a vulnerability).  Do not open a public issue
for an unfixed vulnerability.

Please include:

- the affected version or commit,
- a minimal reproduction,
- the impact and the trust boundary that is crossed,
- any suggested fix or mitigation.

We aim to acknowledge a report within 3 business days, triage it within 10
business days, and ship a fix or documented mitigation within 30 days for high
severity and 90 days for lower severity.  Credit is given unless the reporter
prefers anonymity.

## Trust model

**Untrusted input**

- local data files (CSV, TSV, whitespace, Parquet, Arrow, JSON records),
- remote response bodies and headers,
- source manifests (`--source-config`) and dataset schemas,
- serialized mechanisms, evidence and journals read from a database that was
  not produced by this installation,
- expressions and parameters deserialized from JSON,
- command-line arguments and environment configuration.

**Trusted**

- the local operator who installs and runs NIA,
- the Python interpreter and the installed NumPy/SciPy runtime,
- the package code in this repository.

NIA never executes user-supplied Python, shell, `eval`, `exec`, `pickle` or
`subprocess` code in the core.  A mechanism is data: serialized expression
trees and distributions, not callables.

## Implemented controls

### Remote acquisition

- Explicit host allowlist; there is no default host.
- HTTPS by default; credentials, fragments, non-default ports and redirects are
  rejected.
- Loopback, private, link-local, reserved, multicast and unspecified hosts are
  rejected unless the operator explicitly constructs a policy with
  `allow_private_hosts=True`.  This is the SSRF guard.
- Hard `max_bytes` limit and a response content-type allowlist.
- Every accepted body gets a SHA-256 snapshot and fetch time in provenance.
- Response bodies are parsed in memory/temporary files and are **not** archived
  as raw data.  Evidence is bounded (`max_rows`, default 32) with full summary
  statistics.

### Source manifests and schemas

- A source must declare a licence, citation, URL, schema and units.
- `SourceRegistry` derives the allowlist from those declarations and rejects a
  source without a licence or citation.
- Missing-value sentinels are rejected or explicitly dropped with
  `dropped_rows`/`total_rows` counters; they are never parsed as measurements.

### Persistence and serialization

- SQLite queries are parameterized.
- Mechanisms, evidence and distributions are JSON data; expression
  deserialization validates the operator and rejects unknown operations.
- Memory and journal paths are operator-provided files, not derived from remote
  input.

### Autonomy

- External actions are denied by default (`DenyExternalActions`).
- `--allow-external` is required for remote fetches.
- A stop file and SIGTERM/SIGINT stop a run cleanly.
- `ResourceGovernor` enforces RAM/disk/VRAM budgets and per-branch step/time
  ceilings.
- Every decision, approval, task outcome and resource stop is journaled.

### Supply chain

- Runtime dependencies are limited to NumPy and SciPy; PyArrow is optional.
- CI runs on Python 3.11, 3.12 and 3.13 with pytest, pyflakes and
  `mypy --strict`.
- `benchmarks/release_check.py --full` is the release gate.

## Non-goals

- Sandboxing arbitrary third-party plugins: NIA has no plugin execution.
- Protecting against a malicious local operator or root on the host.
- Side-channel or physical attacks.
- Proving the scientific truth of a mechanism: NIA falsifies and quantifies
  uncertainty; it does not prove.
- LLM safety: the core is not an LLM and contains no token model.

## Hardening checklist

- [x] No `eval`, `exec`, `pickle`, `subprocess` or shell execution in `nia/`.
- [x] Parameterized SQL in memory and journal stores.
- [x] Remote allowlist, HTTPS, redirect/credential/private-host rejection.
- [x] `max_bytes` and content-type limits.
- [x] SHA-256 provenance and bounded evidence.
- [x] JSON-only serialization with validated expression operators.
- [x] Default-deny approval gate, stop switch and resource budgets.
- [x] Security regression tests in `tests/test_security.py`.
