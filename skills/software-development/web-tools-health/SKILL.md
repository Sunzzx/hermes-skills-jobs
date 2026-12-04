---
name: web-tools-health
description: Audit Hermes web backends vs Nous identity gaps.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, web, nous, diagnostics, gateway, firecrawl]
    related_skills: [gateway-log-triage, mcp-oauth-health]
---
# Web Tools Health

Audit `web.backend` / `web.search_backend` / `web.extract_backend` against `auth.json` Nous identity and keyed backend env presence. Report-only by default; optional `--set-backend` rewrites the pin with a timestamped backup. Never prints access tokens, refresh tokens, or API key values.

## When to Use
- Gateway logs spam `web_search backend ... no usable Nous identity` or `Nous Tool Gateway is not available`.
- Firecrawl init fails because managed Nous web is selected without entitlement/login.
- Before unattended cron stretches, confirm web tools will not thrash on a dead `web.backend: nous` pin.
- Don't use this to complete browser/device OAuth; that still requires interactive `hermes auth add nous` / `/login`.

## Prerequisites
- Python 3.10+.
- Readable `config.yaml` and `auth.json` under `$HERMES_HOME` (default `~/.hermes`).
- Write permission on `config.yaml` only when using `--set-backend` (creates `.bak-web-tools-health-*`).

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/web-tools-health
python3 bin/web-tools-health --json
python3 bin/web-tools-health --hermes-home ~/.hermes
python3 bin/web-tools-health --set-backend auto --dry-run
python3 bin/web-tools-health --set-backend auto
python3 bin/web-tools-health --set-backend tavily
```

Exit code `1` means overall status is `needs_login_or_fallback` or `misconfigured`; `0` means ready or degraded_keyless_only.

## Procedure
1. Run a report-only audit; completion means selection, Nous identity status, and fallback candidates are listed without mutating files.
2. If `managed_nous_selected` and `nous_identity.status != ready`, either re-login interactively (`hermes auth add nous`) or clear/replace the pin; completion means a re-audit no longer reports `needs_login_or_fallback` *or* an intentional interactive login is scheduled.
3. Optional unattended pin clear: `--set-backend auto` (dry-run first); completion means `web.backend` is removed and gateway can autodetect/keyless without Nous spam.
4. Optional keyed pin: `--set-backend tavily|firecrawl|perplexity|...` only when the matching env key is present in process env or `HERMES_HOME/.env`.

## Pitfalls
- Clearing the Nous pin does not delete portal credentials; it only stops forcing the managed gateway route.
- `degraded_keyless_only` is not a hard failure: one-shot keyless rescue may still work, but quality/rate limits differ.
- `--set-backend` edits YAML textually to preserve comments; prefer dry-run when config is heavily customized.
- Output is safe relative to raw token JSON, but still review host paths before pasting externally.

## Verification
Run `python3 -m pytest -q tests/test_web_tools_health.py`. On a live host, confirm `needs_login_or_fallback` matches recent `web_tools` / Firecrawl Nous warnings in `gateway.error.log`.
