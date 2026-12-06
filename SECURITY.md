# Security Policy

## Supported versions

Only the latest release receives security fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Instead, use
GitHub's private reporting: open the repository's **Security** tab and click
**Report a vulnerability**.

Include what you found, how to reproduce it, and what an attacker could do
with it. You should get a first answer within 7 days.

## How this project stays secure

- CodeQL scans the code and the workflows on every pull request and weekly.
- `pip-audit` checks every dependency against known vulnerabilities in CI,
  every day.
- Dependabot proposes updates for dependencies and GitHub Actions.
- GitHub Actions are pinned to full commit SHAs, so a moved tag cannot change
  what runs.
- Workflows get read-only tokens unless a job needs more.
- Releases carry a signed build provenance attestation.

The search page shows text from documents that nobody checked, so:

- The page's script puts that text into the page with `textContent`, never
  as HTML, so a document holding `<script>` shows it rather than runs it.
  Elasticsearch's snippets come back as HTML and are taken apart into plain
  text and marks on the server, before the page sees them.
- A strict Content-Security-Policy lets the page run only the scripts it
  loads from its own server, never inline script, and other sites may not
  frame it. Browser tests check both with a hostile document in the index.
- The server answers only requests for its own host names, which stops a
  web page elsewhere from reaching it through DNS rebinding, and it listens
  on 127.0.0.1 unless told otherwise.
- Every parameter of the API has limits, checked before an engine sees it.
  A fuzzy query has a lower length limit of its own, 256 characters,
  because Elasticsearch's fuzzy matching of long words can take it seconds,
  or more memory than its circuit breaker allows. The limits bound a
  query's cost but do not make it small: each word the index does not hold
  is compared with the indexed words like it, for the fuzzy correction or
  for "did you mean", so a plain query of 64 such words can take either
  engine 4 to 5 seconds on SciFact.
- The Docker image runs as a user without root rights. It and the
  Elasticsearch image are pinned by digest, and Dependabot proposes updates.
