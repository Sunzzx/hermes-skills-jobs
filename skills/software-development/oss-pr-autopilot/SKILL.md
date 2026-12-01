---
name: oss-pr-autopilot
description: Daily open-source repository research, strict bug/issue vetting (star count, duplicate PR guard, AI_POLICY/CONTRIBUTING check), reproduction, verified fixing, PR submission, and persistent cycle tracking.
version: 0.2.0
author: Ayush Kandwal (Sunzzx), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [open-source, github, pull-requests, policy-gate, engineering-tracker]
    related_skills: []
---
# OSS PR Autopilot & Daily Research Skill

Operate as a high-rigor open-source contributor on popular, actively maintained repositories across AI/ML, Python, TypeScript/JavaScript, developer tools, and infrastructure.

## Daily Workflow
1. **Discover Candidates (Deduplicated):**
   - Run `oss-pr-autopilot discover --lang Python --lang TypeScript --lang Go --min-stars 500 --limit 10` (skips repos researched within the 7-day cooldown in `~/.hermes/state/OSS_RESEARCH_LEDGER.json`).
   - Examine recent commits, open bug reports, regressions, and existing PRs.
2. **Mandatory Pre-PR Research Gate:**
   - Run `oss-pr-autopilot vet <owner/repo> <issue_number>` AND read `CONTRIBUTING.md`, architecture, and related issue threads.
   - Abort immediately if `competing_prs` is non-empty, `ai_policy == "autonomous_disallowed"`, or the issue cannot be concretely reproduced.
3. **Implementation & Critical Verification:**
   - Fork/branch cleanly in `~/Developer/oss-forge/<repo>`.
   - Reproduce the issue with a failing test first, implement the minimal surgical fix, add regression tests, run the relevant test suite + linters/type checks, and audit your own diff.
   - Never force a PR if no genuine opportunity exists.
4. **Submit & Track:**
   - Commit with a clear message explaining root cause and fix, push to `Sunzzx` fork, and run `gh pr create` following the upstream PR template (or log exact permission/policy blocker and compare URL honestly).
   - Persist every cycle's investigated repos, issues, reproduction results, test outcomes, PRs, and skip reasons into `~/.hermes/state/OSS_RESEARCH_LEDGER.json`, `~/.hermes/OSS_RESEARCH_TRACKER.md`, and `~/.hermes/state/ENGINEERING_BACKLOG.json`.
