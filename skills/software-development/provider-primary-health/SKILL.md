---
name: provider-primary-health
description: Audit/demote hanging primary models from gateway timeouts.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, provider, timeout, fallback, antigravity, gateway]
    related_skills: [antigravity-effort-guard, gateway-log-triage, web-tools-health]
---
# Provider Primary Health

Stop burning 45–70s per turn on a chronically hanging `model.default` (e.g. Antigravity `gemini-4-hydrogen-medium` stale kills) before `fallback_providers` finally fire. Report-only by default; optional demote rewrites primary to the first fallback with a timestamped backup. Never prints tokens or API keys.

## When to Use
- Gateway logs show repeated `stale_call_kill` / `TimeoutError` / `Model fallback: <primary> via <provider> ... using <fallback>`.
- Cron and interactive turns always land on the fallback after a long hang.
- Before long unattended stretches, confirm the configured primary is not a dead weight.
- Don't use this to debug dual `--effort` invalid model selection — that is `antigravity-effort-guard`.
- Don't use this to restart the gateway from a supervised session.

## Prerequisites
- Python 3.10+.
- Readable `$HERMES_HOME/config.yaml` and ideally `logs/gateway.error.log`.
- Write permission on `config.yaml` only when demoting or `--set-primary` (creates `.bak-provider-primary-health-*`).

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/provider-primary-health
python3 bin/provider-primary-health --json
python3 bin/provider-primary-health --window-hours 24 --min-fallbacks 3
python3 bin/provider-primary-health --demote-to-fallback --dry-run
python3 bin/provider-primary-health --demote-to-fallback
python3 bin/provider-primary-health --set-primary grok-composer-2.5-fast --set-provider xai-oauth
```

Exit codes: `0` healthy / ok after demote / under threshold; `1` chronic_timeout needing action; `2` misconfigured or no fallback available.

## Procedure
1. Run a report-only audit; completion means selection, hit counts, and recommend are printed without mutating files.
2. If `status=chronic_timeout` and a fallback exists, dry-run demote first; completion means dry-run shows the target model/provider.
3. Apply `--demote-to-fallback` (or explicit `--set-primary` / `--set-provider`); completion means `verify_ok` and a backup path are reported.
4. Let the gateway reload config naturally (do not `hermes gateway restart` from inside the supervised tree). Re-audit after the next turn; completion means new primary no longer accumulates timeout hits, or operator intentionally restored Antigravity after fixing `agy`.

## Pitfalls
- Demote does not delete Antigravity credentials; it only stops forcing a hanging primary.
- Prefer `hermes config set` under the hood when available so the live gateway does not immediately rewrite a hand-edited `config.yaml` from memory.
- Gateway may still keep the old primary in memory until a natural reload — demote alone does not kill the live process; do not `hermes gateway restart` from inside the supervised tree.
- Thresholds default to 3 fallbacks or 5 timeout/stale hits in the window; noisy short windows can look healthy.
- Telegram/Discord timeouts are ignored; only primary model/provider lines count.
- `--force` is required to demote when under the chronic threshold.

## Verification
Run `python3 -m pytest -q tests/test_provider_primary_health.py`. On a live host, confirm `chronic_timeout` matches recent `Model fallback` lines for `model.default` in `gateway.error.log`.

## Sticky pin (v0.2)

- Successful `--demote-to-fallback` / `--set-primary` writes `~/.hermes/state/PROVIDER_PRIMARY_PIN.json`.
- `--enforce-pin` re-applies the pin when the live gateway rewrites `config.yaml` back to a hanging primary.
- Audit status `pin_drift` means config diverged from the sticky pin.
