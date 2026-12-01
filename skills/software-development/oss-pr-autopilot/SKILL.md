---
name: oss-pr-autopilot
description: Vet upstream open-source issues against star count, duplicate PRs, and repository AI_POLICY/CONTRIBUTING guidelines, and track deliverables across verified lifecycle stages.
version: 0.1.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [open-source, github, pull-requests, policy-gate, engineering-tracker]
    related_skills: []
---
# OSS PR Autopilot & Accountability Skill

Automate pre-flight vetting before writing or submitting open-source pull requests, and record every engineering task honestly in `~/.hermes/state/ENGINEERING_BACKLOG.json` and `~/.hermes/ENGINEERING_TRACKER.md`.

## When to Use
- Before starting work on any upstream open-source issue (`>= 100` stars).
- Before opening a PR, to confirm zero competing open/merged PRs and verify `AI_POLICY.md` / `CONTRIBUTING.md`.
- After implementing, testing, pushing, or submitting a PR, to advance its verified lifecycle stage (`Proposed` -> `In progress` -> `Implemented locally` -> `Tested` -> `Committed and pushed` -> `PR submitted` -> `PR merged`).

## How to Run
- Vet an upstream issue:
  `oss-pr-autopilot vet <owner/repo> <issue_number>`
- Advance a tracked task and regenerate the Markdown ledger:
  `oss-pr-autopilot update-task <task_id> --status "PR submitted" --link "https://github.com/..." --work "..."`

## Rules
1. Never submit an autonomous PR to a repository whose `AI_POLICY.md` / `CONTRIBUTING.md` prohibits autonomous agents (`ai_policy == "autonomous_disallowed"`). Stage a clean rebased branch + compare URL for human review instead.
2. Always write/run a failing reproduction check first, pass the relevant test suite and linters, and verify `gh pr create` before marking `PR submitted`.
