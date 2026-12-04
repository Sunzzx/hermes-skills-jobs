---
name: provider-timeout-clamp
description: Clamp hanging provider timeouts to cut fallback tax.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, provider, timeout, fallback, antigravity, gateway]
    related_skills: [provider-primary-health, gateway-log-triage, antigravity-effort-guard]
---
# Provider Timeout Clamp

When a hanging primary (commonly Antigravity `gemini-4-hydrogen-medium`) still sits in `model.default`—because the live gateway rewrote `config.yaml` from memory after a demote—every turn still burns the full `providers.<name>.request_timeout_seconds` / `stale_timeout_seconds` (often 45s) before `fallback_providers` fire. This skill audits gateway timeout tax and optionally clamps those provider timeouts to a short target (default 12s) so fallback is cheap even while pin drift persists. Report-only by default; never prints tokens or API keys.

## When to Use
- `gateway.error.log` shows repeated `stale_call_kill` / `TimeoutError` / `Model fallback` for the configured primary with ~45–70s waits.
- `provider-primary-health` reports `pin_drift` or demote keeps getting undone by gateway memory rewrite.
- Before long unattended cron stretches, cut worst-case primary hang tax without requiring a supervised-tree gateway restart.
- Don't use this to change which model is primary — that is `provider-primary-health`.
- Don't use this to fix dual `--effort` invalid model selection — that is `antigravity-effort-guard`.
- Don't restart the gateway from inside a supervised session.

## Prerequisites
- Python 3.10+.
- Readable `$HERMES_HOME/config.yaml` and ideally `logs/gateway.error.log`.
- Write permission on `config.yaml` only when applying (creates `.bak-provider-timeout-clamp-*`).

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/provider-timeout-clamp
python3 bin/provider-timeout-clamp --json
python3 bin/provider-timeout-clamp --window-hours 24 --min-fallbacks 3
python3 bin/provider-timeout-clamp --apply --dry-run
python3 bin/provider-timeout-clamp --apply --target-seconds 12
python3 bin/provider-timeout-clamp --apply --force --target-seconds 10
```

Exit codes: `0` healthy / already clamped / ok after apply; `1` needs_clamp; `2` misconfigured.

## Procedure
1. Run a report-only audit; completion means primary, current timeouts, hit counts, observed timed-after tax, and recommend are printed without mutating files.
2. If `status=needs_clamp`, dry-run apply first; completion means dry-run shows target provider and seconds.
3. Apply `--apply --target-seconds 12` (or `--force` under threshold); completion means `verify_ok`, backup path, and `~/.hermes/state/PROVIDER_TIMEOUT_CLAMP.json` are written.
4. Prefer pairing with `provider-primary-health --enforce-pin` so primary also returns to the sticky healthy model when config drift allows.
5. Let the gateway reload config naturally (do not `hermes gateway restart` from the supervised tree). Re-audit after the next primary hang; completion means observed timed-after values track the new clamp, or operator restored longer timeouts after fixing the provider.

## Pitfalls
- Clamp does not remove Antigravity credentials or change `model.default`; it only shortens how long Hermes waits before fallback.
- Prefer `hermes config set` under the hood when available; textual rewrite is the verified fallback.
- Gateway may still hold old timeout values in memory until a natural reload — clamp alone does not kill the live process.
- Thresholds default to 3 fallbacks or 5 timeout/stale hits in the window and current timeout ≥ 30s; noisy short windows can look healthy.
- Telegram/Discord timeouts are ignored; only primary model/provider lines count.
- `--force` is required to clamp when under the chronic threshold.
- After a successful demote to a healthy primary, you may raise timeouts again manually; this tool does not auto-restore prior values (they are recorded in the clamp state JSON and backup).

## Verification
Run `python3 -m pytest -q tests/test_provider_timeout_clamp.py`. On a live host, confirm `needs_clamp` matches recent primary `Model fallback` lines and that post-apply `providers.<provider>.request_timeout_seconds` equals the target.
