# ADR-0007: Licence and governance for NIA 1.0

**Status:** proposed - owner decision required
**Date:** 2026-12-05
**Deciders:** repository owner

## Context

NIA is a public repository with no licence file.  In the absence of a licence,
default copyright applies: the code is visible, but no permission is granted to
use, modify or redistribute it.  Phase 8 requires an explicit licence and a
governance model before a formal distribution.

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

## Recommendation

Apache-2.0 is recommended because it is permissive for scientific and
commercial use and includes an explicit patent grant.  The governance rules in
`GOVERNANCE.md` already protect the vision independently of the licence.

## Decision

No licence is chosen by this ADR.  The decision belongs to the repository
owner, who must:

1. choose one of the options above (or another OSI-approved licence),
2. add the full `LICENSE` text,
3. add the licence to `pyproject.toml`,
4. update this ADR to `accepted` with the chosen option.

Until then, a `v1.0.0` tag may identify a code snapshot for testing and review,
but it is **not** a grant of distribution rights.

## Consequences

- Positive: no accidental licensing is made on the owner's behalf; the release
  can proceed technically while the legal decision stays explicit.
- Negative: without a licence, external contribution and redistribution are
  legally restricted; the release checklist keeps this as a blocking owner
  decision for formal distribution.
- Neutral: the governance model in `GOVERNANCE.md` is independent of the
  licence choice and can be adopted immediately.
