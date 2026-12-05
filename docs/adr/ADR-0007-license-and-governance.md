# ADR-0007: Licence and governance for NIA 1.0

**Status:** accepted
**Date:** 2026-12-05
**Deciders:** repository owner

## Context

NIA is a public repository.  Phase 8 requires an explicit licence and a
governance model before a formal distribution.  The owner chose a copyleft
licence to keep derivative versions of the mechanism engine open.

The project depends only on NumPy and SciPy at runtime (PyArrow is optional).
It is intended as a scientific reasoning engine, not as a hosted service, and
the vision forbids an LLM core.  A licence must not create an incentive to turn
NIA into a memorisation or prediction-only system; that constraint belongs to
the vision and to governance, not to the licence text.

## Options

1. **Apache-2.0** - permissive, includes an express patent grant, requires
   attribution and notice preservation.  Friendly to research and commercial
   adoption.
2. **MIT** - short and permissive, no express patent grant.  Lowest friction,
   weaker patent clarity.
3. **AGPL-3.0** - copyleft including network use.  Strong reciprocity, but a
   barrier for embedding in closed products.
4. **Proprietary or dual licence** - owner-controlled terms, potentially with a
   commercial licence.  Maximum control, minimum external contribution.

## Recommendation (historical)

Apache-2.0 was recommended for permissive scientific and commercial use with an
explicit patent grant.  The owner chose GPL-3.0 instead to require reciprocity
for derivative distributions.  The recommendation is kept here for history; it
does not override the decision.

## Decision

The project is licensed under **GNU General Public License, version 3 only**
(`GPL-3.0-only`).

- The full license text is in `LICENSE` (official GPL-3.0 text, 29 June 2007).
- The project copyright and GPL notice are in `NOTICE`.
- `pyproject.toml` declares `license = { text = "GPL-3.0-only" }` and the GPLv3
  classifier.
- The SPDX identifier is `GPL-3.0-only`.

GPL-3.0 is a distribution copyleft: if you distribute a modified version, you
must provide the corresponding source under GPL-3.0.  It does **not** contain
the AGPL network-use clause; running an unmodified or modified copy as a
network service is not by itself distribution under GPL-3.0.  If network-use
reciprocity is required later, that is a new ADR (AGPL-3.0).

## Consequences

- Positive: derivative distributions stay open; the mechanism engine cannot be
  turned into a closed memorisation or prediction-only product without
  releasing the corresponding source.
- Negative: GPL-3.0 is incompatible with closed proprietary embedding; some
  commercial adopters will require a separate licence from the owner.
- Neutral: the governance model in `GOVERNANCE.md` is independent of the
  licence and remains in force.
- The copyright holder is written as "NIA contributors" in `NOTICE`; the owner
  may replace it with a legal name without changing the licence.
