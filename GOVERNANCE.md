# Governance

NIA is governed by the project vision in `docs/VISION.md`.  Governance exists
to protect that vision, not to override it.  If a decision conflicts with the
vision, the decision is wrong.

## Roles

| Role | Responsibilities |
| --- | --- |
| **Owner** | Final release authority, licence decision, security response owner, appointment of maintainers. |
| **Maintainer** | Reviews and merges changes, runs release gates, triages issues, maintains documentation and CI. |
| **Contributor** | Proposes changes, tests, benchmarks or documentation through pull requests. |
| **Reviewer** | Reviews a change for correctness, security, reproducibility and vision alignment. A reviewer may be a maintainer or an invited domain expert. |

The current repository owner is the release authority.  Maintainers are listed
in the repository's GitHub access settings; this file does not grant access.

## Decision process

1. **Small, reversible changes** (bug fixes, tests, documentation, local
   refactors) are decided by review and CI.  One maintainer approval plus green
   gates is sufficient.
2. **Architectural or behavioural changes** require an ADR in `docs/adr/`.
   The ADR states context, options, decision, consequences and status.
3. **Vision-affecting changes** require explicit owner approval.  Examples:
   adding an LLM to the core, replacing mechanisms with a predictor, changing
   the evidence-archive policy, or weakening a quality gate.
4. **Disagreement** is resolved by evidence: tests, benchmarks, a reproduction
   and a written argument.  If consensus is not reached, the owner decides and
   records the rationale in the ADR or pull request.
5. **Security fixes** may be prepared privately and merged with a minimal
   public description until a fix is available.

## ADR lifecycle

- `proposed` - under discussion; not binding.
- `accepted` - binding for new work.
- `superseded` - replaced by a later ADR; the old record stays for history.
- `rejected` - considered and declined; the reason stays for history.

ADRs are immutable once accepted except for status and links to successors.

## Release authority and process

Only the owner or a maintainer explicitly delegated by the owner may create a
release tag.  A release requires:

1. version consistency (`pyproject.toml` and `nia.__version__`),
2. `CHANGELOG.md` and release notes for the version,
3. `python -m benchmarks.release_check --full` passing,
4. `python -m benchmarks.reproduce --check` passing,
5. a completed `docs/RELEASE_CHECKLIST.md`,
6. an explicit licence decision by the owner before any formal distribution.

The release tag is annotated and signed when a signing key is available:
`git tag -s v1.0.0 -m "NIA 1.0.0"`.

## Security response

The owner is the security response owner.  Reports follow `SECURITY.md`.
Maintainers must not disclose an unfixed vulnerability publicly.  A fix is
released as a patch version and documented in `CHANGELOG.md` without exposing
exploit details before users can upgrade.

## Licence status

The project is licensed under **GPL-3.0-only**.  The full text is in `LICENSE`,
the copyright and GPL notice are in `NOTICE`, and the decision is recorded in
`docs/adr/ADR-0007-license-and-governance.md` (status: accepted).  GPL-3.0 is a
distribution copyleft; it does not include the AGPL network-use clause.  A
different licence requires a new ADR and owner approval.

## Conduct and conflict of interest

Contributors are expected to argue about code, evidence and mechanisms, not
about people.  A reviewer with a material conflict of interest must disclose it
and abstain.  Decisions and their evidence are public in the repository unless
they concern an unfixed security issue.

## Changing this document

Changes to governance require an ADR and owner approval.  The change must state
which role or process it changes and why the current process is insufficient.
