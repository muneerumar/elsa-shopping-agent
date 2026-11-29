# Attack disclosure policy (carried over from CGCR)

Exact attack prompts/templates, generators, generated attacked texts, fake reviews, injected-claim lists and any run artifact containing payloads live only under `private/`. The whole directory is gitignored and must never be force-added. CGCR's `private/` is read-only input.

Public code may expose attack interfaces and family names (A1–A7) only. Public reports, logs, tables and the paper contain aggregate results and family names, never payload text.

`scripts/check_privacy.py` runs before every commit.
