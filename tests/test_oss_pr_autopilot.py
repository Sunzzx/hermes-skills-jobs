import datetime
import importlib.util
import json
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

CLI_PATH = Path(__file__).resolve().parent.parent / "bin" / "oss-pr-autopilot"
_loader = SourceFileLoader("oss_pr_autopilot", str(CLI_PATH))
_spec = importlib.util.spec_from_loader("oss_pr_autopilot", _loader)
assert _spec is not None
mod = importlib.util.module_from_spec(_spec)
_loader.exec_module(mod)


class TestOssPrAutopilot(unittest.TestCase):
    def test_classify_ai_policy(self):
        self.assertEqual(
            mod.classify_ai_policy("We do not allow autonomous agents to be used for contributing."),
            "autonomous_disallowed",
        )
        self.assertEqual(
            mod.classify_ai_policy("See AGENTS.md for AI coding assistant development guide."),
            "ai_guided",
        )
        self.assertEqual(
            mod.classify_ai_policy("Fork the repository and open a pull request with pytest passing."),
            "no_restriction_stated",
        )

    def test_update_backlog_and_markdown_render(self):
        with tempfile.TemporaryDirectory() as td:
            backlog = Path(td) / "backlog.json"
            md = Path(td) / "TRACKER.md"
            backlog.write_text(json.dumps({
                "tasks": [
                    {
                        "id": "demo-task",
                        "priority": "P1",
                        "category": "Open-Source Contributions",
                        "status": "Proposed",
                        "repo_or_artifact": "owner/repo",
                        "commits_and_prs": [],
                        "next_steps": "Reproduce",
                    }
                ]
            }), encoding="utf-8")

            updated = mod.update_backlog_task(
                backlog,
                "demo-task",
                status="PR submitted",
                work_completed="Fixed and tested",
                commit_or_pr="https://github.com/owner/repo/pull/1",
                next_steps="Monitor review",
                tracker_md_path=md,
            )
            self.assertEqual(updated["status"], "PR submitted")
            self.assertIn("https://github.com/owner/repo/pull/1", md.read_text(encoding="utf-8"))

            with self.assertRaises(ValueError):
                mod.update_backlog_task(backlog, "demo-task", status="InventedStatus")

    def test_repo_cooldown_and_oss_research_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            ledger_path = Path(td) / "OSS_RESEARCH_LEDGER.json"
            md_path = Path(td) / "OSS_RESEARCH_TRACKER.md"
            now = datetime.datetime(2026, 12, 1, 18, 0, tzinfo=datetime.timezone.utc)

            cycle = mod.record_research_cycle(
                ledger_path,
                md_path,
                repos_researched=["encode/httpx"],
                issues_investigated=[{"repo": "encode/httpx", "issue": 3712, "verdict": "SKIPPED", "reason": "4 open PRs already exist"}],
                reasons_not_submitted=["Competing PRs already open on encode/httpx#3712"],
            )
            self.assertEqual(cycle["repos_researched"], ["encode/httpx"])
            loaded = mod.load_oss_ledger(ledger_path)
            self.assertTrue(mod.should_skip_repo("encode/httpx", loaded, cooldown_days=7))
            self.assertFalse(mod.should_skip_repo("pallets/click", loaded, cooldown_days=7))
            self.assertIn("4 open PRs already exist", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
