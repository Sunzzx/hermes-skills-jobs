---
name: cron-deliver-hygiene
description: Audit/fix invalid cron deliver tokens (silent→local).
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, cron, delivery, silent, local, gateway]
    related_skills: [gateway-log-triage, mcp-oauth-health, provider-primary-health]
---
# Cron Deliver Hygiene

Stop `delivery_failed` spam from jobs that use non-resolvable `deliver` aliases like `silent`, `none`, or `off`. Hermes only treats **`local`** as intentional no-external-delivery (see `cron/scheduler_delivery.py`); anything else that does not resolve logs:

`no delivery target resolved for deliver=silent`

even when the underlying script succeeded.

## When to Use
- `gateway.error.log` shows `Job '...': no delivery target resolved for deliver=silent`.
- `jobs.json` entries have `last_status: delivery_failed` with `last_delivery_error` about unresolved deliver.
- After creating script-only (`no_agent: true`) maintenance jobs that should not WhatsApp/Telegram the operator.
- Don't use this to change WhatsApp/origin routing for jobs that should notify humans.

## Prerequisites
- Python 3.10+.
- Readable `$HERMES_HOME/cron/jobs.json`.
- Write permission on `jobs.json` only when applying `--fix` (creates `.bak-cron-deliver-hygiene-*`).

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/cron-deliver-hygiene
python3 bin/cron-deliver-hygiene --json
python3 bin/cron-deliver-hygiene --fix --dry-run
python3 bin/cron-deliver-hygiene --fix
```

Exit codes: `0` clean / fixed; `1` invalid tokens remain (report-only) or fix incomplete; `2` missing/unreadable jobs file or write failure.

## Procedure
1. Run report-only; completion means invalid jobs (if any) are listed with their `deliver` values.
2. Dry-run `--fix`; completion means rewrites show `silent|none|off|… → local` without writing.
3. Apply `--fix`; completion means `verify_ok`, a backup path, and re-audit `status=clean`.
4. Leave gateway running; next cron tick should no longer warn about unresolved `deliver=silent`.

## Pitfalls
- `local` means no chat delivery — output still lands in job `last_output` / run history.
- Multi-target `deliver` lists that mix valid platforms with aliases are left alone (not auto-rewritten).
- Clearing sticky `delivery_failed` only happens when the error text matches unresolved deliver target; real script failures are preserved.
- Do not invent new aliases; always use `local` for quiet jobs and `whatsapp` / `origin` / `platform:chat_id` for human delivery.

## Verification
Run `python3 -m pytest -q tests/test_cron_deliver_hygiene.py`. On a live host, confirm `cron-deliver-hygiene` exits 0 and gateway logs stop emitting `deliver=silent` warnings after the next scheduled tick.
