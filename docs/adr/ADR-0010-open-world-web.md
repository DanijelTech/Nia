# ADR-0010: Open-world web observation

**Status:** accepted
**Date:** 2026-12-05
**Deciders:** repository owner

## Context

The previous policy allowed only a small set of pre-declared structured sources
and explicitly forbade browser automation and HTML scraping.  The owner has
made the requirement explicit: NIA must observe the open internet, not only a
prepared allowlist, because understanding the world requires contact with the
world outside a controlled box.

The vision still forbids an LLM as the core.  Open-web text is untrusted and
may contain prompt injection, contradictions, advertising, paywalls and
personal data.  A web observer must therefore be a sensor, not an authority.

## Decision

1. Add `nia/web/` as an **open-world observer**:
   - arbitrary public HTTPS URLs, no source allowlist,
   - `robots.txt`, request pacing, `User-Agent`, bounded bytes/pages/depth,
   - SSRF guard: loopback, private, link-local and reserved hosts are rejected
     unless explicitly opted in for tests,
   - no credentials, fragments, non-default ports or redirects beyond the cap,
   - content-type allowlist.
2. Extract only bounded structured material:
   - title/meta, links, JSON-LD, HTML tables, short text excerpt,
   - claims with URL, SHA-256, citation, unknown/declared licence and
     confidence,
   - a concept graph of pages, entities and table columns.
3. Never store the full HTML body.  Store page metadata, bounded tables/excerpt,
   claims and concepts with provenance; the raw body is discarded after
   extraction.
4. A web claim is a **candidate**, not a truth.  It must be tested or falsified
   by the mechanism engine.  Text excerpts are explicitly marked unstructured.
5. A prose reader (NLP/LLM) may be added later as a **non-core sensor** that
   returns claims with provenance.  It must not become the reasoning core, and
   its output is untrusted input like any other web page.
6. Do not bypass logins, paywalls, CAPTCHAs or robots.txt.  Do not store
   personal data.  Respect site terms and rate limits.
7. Continuous mode accepts `--web-seed`, `--web-observe-every`,
   `--web-max-pages`, `--web-depth`, `--web-cross-site` and
   `--web-request-delay`.

## Consequences

- Positive: NIA can observe the open internet, discover new entities and
  claims, and ground them in a bounded audit trail.
- Negative: open-web data is noisy, contradictory, often unlicensed and
  sometimes adversarial.  Understanding will be slower and more uncertain than
  on clean APIs.
- Neutral: synthetic benchmarks remain unit tests; they are no longer the
  definition of success.  Real-world observation and falsification are the
  primary evidence.
- The old “no browser/HTML” rule is superseded by this ADR.  Headless login,
  paywall bypass and raw-page archiving remain forbidden.
