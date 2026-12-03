---
name: gateway-log-triage
description: Group recurring Hermes gateway errors into actionable signatures.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, gateway, logs, diagnostics, incident-triage]
    related_skills: []
---
# Gateway Log Triage

Analyze Hermes gateway error logs locally to collapse repeated failure events into stable signatures, count occurrences, and suggest a cautious next diagnostic step. It uses only Python's standard library and does not modify logs or contact providers.

## When to Use
- Repeated errors or warnings appear in a Hermes gateway log.
- Compare recurring failures from a captured log or pipe.
- Don't use this tool as a substitute for reading surrounding context before changing production configuration.

## Prerequisites
- Python 3.10 or newer.
- A readable Hermes gateway log; redact sensitive content before sharing reports.

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/gateway-log-triage ~/.hermes/logs/gateway.error.log
python3 bin/gateway-log-triage ~/.hermes/logs/gateway.error.log --json --limit 20
cat incident.log | python3 bin/gateway-log-triage -
```

The analyzer emits counts, line spans, normalized messages, and suggested checks. It does not claim root cause. It masks long token-like strings, addresses, thread IDs, and long numeric IDs in displayed signatures.

## Procedure
1. Run against the smallest relevant log window or a copied excerpt; completion means a report is returned without modifying the source.
2. Group findings by recurrence count, then inspect nearby original log lines for the leading signature; completion means causal context is reviewed before action.
3. Apply only a verified configuration or authorization change, and rerun the command on a fresh log excerpt to confirm the signature stops recurring.

## Pitfalls
- Normalization is intentionally conservative; similar messages with distinct wording may remain separate.
- A frequency count is not proof of impact or root cause.
- Recommendations are diagnostic leads, not automated remediation.
- Output is safer to share than raw logs, but review it for environment-specific identifiers.

## Verification
Run `python3 -m pytest -q tests/test_gateway_log_triage.py`. For a live file, confirm the reported event count and line ranges against the source log before acting.
