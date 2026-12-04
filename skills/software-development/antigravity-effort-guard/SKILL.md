---
name: antigravity-effort-guard
description: Use when agy rejects model+effort. Audits/fixes double --effort.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [antigravity, agy, provider, model, effort, gateway]
    related_skills: [antigravity-cli, web-tools-health, mcp-oauth-health]
---

# Antigravity Effort Guard

Stop Hermes from calling `agy` with **both** an effort-suffixed model id and
`--effort`, which fails as:

```text
invalid model selection (--model "gemini-…-high" --effort "high")
```

## Verified `agy` contract (2026-12-04)

| Invocation | Result |
|---|---|
| `--model gemini-4-hydrogen --effort high` | OK |
| `--model gemini-4-hydrogen-high` | OK |
| `--model gemini-4-hydrogen-high --effort high` | FAIL / empty conversation |
| `--model gemini-3.8-flash-high --effort high` | FAIL invalid model selection |
| `--model gemini-3.8-flash --effort high` | FAIL (legacy flash does not take `--effort`) |

**Rules encoded in `resolve_model_and_effort`:**

1. **Hydrogen family:** return bare base + CLI `--effort` (including `xhigh`).
2. **Legacy flash / 3.1-pro:** bake effort into the model suffix; return `effort=None`.
3. **Claude / GPT-OSS:** never send `--effort`.

## CLI

```bash
antigravity-effort-guard              # audit contract + installed plugin models.py
antigravity-effort-guard --self-test # contract only
antigravity-effort-guard --apply     # backup + write fixed models.py into plugin tree
antigravity-effort-guard --json
```

Exit codes: `0` ok, `1` needs apply, `2` contract failed.

## When to use

- Gateway logs show `invalid model selection` / `Antigravity model error` with dual effort.
- After `agy models` catalog changes (e.g. flash → hydrogen).
- Before blaming provider outages for systematic Antigravity failures.
