---
name: skill-shadow-auditor
description: Detect nested skills symlink loops and shadow collisions.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, skills, diagnostics, symlinks, shadowing]
    related_skills: [gateway-log-triage]
---
# Skill Shadow Auditor

Audit Hermes skill roots for self-referential `skills/skills` symlink loops and duplicate skill-name shadow collisions across local and external directories. Report-only by default; optional safe fix removes only self-referential nested `skills` symlinks.

## When to Use
- Gateway logs spam `Skill '…' … is shadowed by a higher-precedence copy`.
- Paths like `…/skills/skills/skills/…` appear in skill warnings.
- After adding `skills.external_dirs` or installing Codex/Claude superpowers packs.
- Don't use this as a general skills installer or registry builder.

## Prerequisites
- Python 3.10+.
- Readable skill roots (defaults: `~/.hermes/skills`, `~/.agents/skills`, `~/.gemini/config/skills`).
- Write permission on the offending symlink path only when using `--fix`.

## How to Run
From the repository root, invoke `terminal`:

```bash
python3 bin/skill-shadow-auditor
python3 bin/skill-shadow-auditor --json
python3 bin/skill-shadow-auditor --root local=~/.hermes/skills --root external=~/.agents/skills
python3 bin/skill-shadow-auditor --fix --dry-run
python3 bin/skill-shadow-auditor --fix
```

Exit code `1` means remaining safe-fix candidates or nested path pollution; `0` means clean.

## Procedure
1. Run a report-only audit on the default roots; completion means symlink issues, nested paths, and shadow collisions are listed without filesystem changes.
2. Confirm each `SAFE_FIX` candidate is a `skills` symlink whose target is the parent skills directory (self-loop); completion means no unrelated directories are targeted.
3. Apply `--fix` (or `--fix --dry-run` first); completion means self-loop symlinks are removed and a re-audit reports `safe_fixes=0`.
4. Leave non-safe nested or cross-root shadows for manual review (for example keep the higher-precedence local copy and drop a redundant external mount).

## Pitfalls
- The auditor skips following `skills`→`skills` loops during discovery so scans stay finite; enabling naive recursive symlink follow elsewhere can still hang other tools.
- Shadow collisions are informational: local Hermes skills intentionally override external packs.
- `--fix` never deletes real directories or non-symlink paths.
- A clean audit does not prove every external pack is desirable—only that nested loop pollution is gone.

## Verification
Run `python3 -m pytest -q tests/test_skill_shadow_auditor.py`. On a live host, re-run the auditor after `--fix` and confirm gateway skill-shadow warnings stop after the next gateway skill scan.
