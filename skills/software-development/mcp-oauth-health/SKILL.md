---
name: mcp-oauth-health
description: Audit Hermes MCP OAuth tokens and login gaps.
version: 0.2.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, mcp, oauth, diagnostics, gateway]
    related_skills: [gateway-log-triage]
---
# MCP OAuth Health

Audit Hermes `mcp_servers` against `HERMES_HOME/mcp-tokens` to classify each server as ready, refreshable, needs interactive login, stdio-local, or disabled. Report-only by default; optional cleanup removes only stale empty/`>1h` `*.json.refresh.lock` files; optional `--park-needs-login` sets `enabled: false` on OAuth gaps so the gateway stops non-interactive OAuth spam. Never prints access or refresh token values.

## When to Use
- Gateway logs spam `MCP OAuth setup failed` / `non-interactive environment and no cached tokens`.
- Token refresh failures (`Token refresh failed: 400/403`) after long idle periods.
- Before a long unattended cron/gateway stretch, confirm which OAuth MCPs will fail closed.
- To silence unattended spam without deleting integrations: park needs_login servers, re-enable after interactive `hermes mcp login`.
- Don't use this to complete browser OAuth; that still requires `hermes mcp login <server>` interactively.

## Prerequisites
- Python 3.10+.
- Readable `config.yaml` and `mcp-tokens/` under `$HERMES_HOME` (default `~/.hermes`).
- Write permission on lock files only when using `--clear-stale-locks`.
- Write permission on `config.yaml` when using `--park-needs-login` (creates `.bak-mcp-oauth-park-*`).

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/mcp-oauth-health
python3 bin/mcp-oauth-health --json
python3 bin/mcp-oauth-health --hermes-home ~/.hermes
python3 bin/mcp-oauth-health --clear-stale-locks --dry-run
python3 bin/mcp-oauth-health --clear-stale-locks
python3 bin/mcp-oauth-health --park-needs-login --dry-run
python3 bin/mcp-oauth-health --park-needs-login
python3 bin/mcp-oauth-health --park-needs-login --also-park-refreshable
python3 bin/mcp-oauth-health --park-needs-login --park-name canva --park-name gitlab
```

Exit code `1` means one or more enabled OAuth servers need interactive login; `0` means no `needs_login` gaps; `2` means park write failed.

## Procedure
1. Run a report-only audit; completion means every configured MCP has a status and recommendation without mutating files.
2. For each `needs_login` name, schedule an interactive `hermes mcp login <name>` outside cron; completion means tokens appear as `<name>.json` with `has_access_token=true`.
3. Optionally clear stale refresh locks with `--clear-stale-locks` (dry-run first); completion means empty or aged lock files are removed and a re-audit no longer flags them.
4. For unattended gateway spam, park with `--park-needs-login` (dry-run first). Completion means those servers have `enabled: false`, a backup exists, and re-audit shows `disabled` / empty `needs_login`. Gateway only stops probing after a natural config reload/restart — never restart the supervised gateway from inside its process tree.
5. Leave intentionally disabled or stdio servers alone; completion means only OAuth HTTP gaps drive follow-up.

## Pitfalls
- `refreshable` is not failure: expired access with a refresh token may still recover on the next capable connect; repeated 400/403 refresh errors still need re-login or `--also-park-refreshable`.
- Parking is reversible: restore from `.bak-mcp-oauth-park-*` or set `enabled: true` after interactive login.
- Orphan token files for removed server names are reported, not deleted.
- Output is safe to share relative to raw token JSON, but still review host paths before pasting externally.
- Do not `hermes gateway restart` from a supervised agent/cron tree; parking takes effect on the next natural reload.

## Verification
Run `python3 -m pytest -q tests/test_mcp_oauth_health.py`. On a live host, confirm `needs_login` matches servers that emit non-interactive OAuth warnings in `gateway.error.log`. After `--park-needs-login`, re-audit should show those servers as `disabled` and gateway should stop new OAuth probes once config is reloaded.
