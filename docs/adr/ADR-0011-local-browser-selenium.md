# ADR-0011: Local browser automation with Selenium

**Status:** accepted
**Date:** 2026-12-05
**Deciders:** repository owner

## Context

NIA can fetch and parse static HTTP/HTML, but many real pages require
JavaScript, clicks, search-result pages and a rendered DOM.  The owner requires
autonomous observation on a local machine where Chrome and Firefox are
installed.  A browser is an interactive application, not a programmatic API;
an automation driver is required.

## Decision

1. Add `nia/browser/` using **Selenium** as the local browser controller:
   - Chrome and Firefox,
   - installed browser binary or PATH discovery,
   - headless or headed,
   - `BrowserPolicy` with bounded pages/depth/source size.
2. Use a **dedicated browser profile by default**.  Using an existing personal
   profile requires both `--browser-profile` and `--use-existing-profile`.
   The existing profile contains cookies, sessions, history and credentials;
   it is never used silently.
3. Add `BrowserObserver`:
   - search through DuckDuckGo/Bing/Google,
   - open results in the local browser,
   - extract HTML/JSON-LD/tables/links with the existing `WebPage` parser,
   - follow links within the configured depth/breadth,
   - store only bounded claims/concepts, never the full page.
4. `--enter-domain` can run without `--seed` when `--browser` is supplied:
   the domain name generates search queries, and search results seed the
   frontier.  This is the autonomous discovery path.
5. Selenium is an optional extra (`pip install -e ".[browser]"`).  Without it,
   `SeleniumBrowser.start()` raises `BrowserUnavailable`; NIA never pretends a
   browser is running.
6. Do not bypass logins, paywalls, CAPTCHAs or robots.  Do not use the personal
   profile without explicit opt-in.  Browser content is untrusted and is never
   executed as instructions.
7. A browser is a sensor, not the reasoning core.  Prose understanding still
   requires a reader/world model; tables and structured extracts are the first
   reliable path.

## Consequences

- Positive: NIA can autonomously search and open real rendered pages on the
  owner's local machine, including JavaScript-heavy sites.
- Negative: Selenium/browser/driver installation is required; selectors for
  search engines are brittle and may need maintenance; a personal profile is a
  high-risk opt-in.
- Neutral: the remote sandbox cannot control the owner's local browser.  The
  code and setup run locally; real-browser verification is a local acceptance
  step.
