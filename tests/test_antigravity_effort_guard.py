"""Unit tests for antigravity-effort-guard (no network, no secrets)."""
from __future__ import annotations

import runpy
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "antigravity-effort-guard"
module = runpy.run_path(str(SCRIPT))


def test_contract_all_pass():
    result = module["run_contract_tests"]()
    assert result["ok"] is True
    assert result["failed"] == 0
    assert result["passed"] == result["cases"]
    assert result["cases"] >= 12


def test_flash_never_returns_effort_flag():
    resolve = module["resolve_model_and_effort"]
    model, effort = resolve("gemini-3.8-flash-high", "high")
    assert model == "gemini-3.8-flash-high"
    assert effort is None
    model2, effort2 = resolve("gemini-3.8-flash", "high")
    assert model2.endswith("-high")
    assert effort2 is None


def test_hydrogen_uses_bare_base_plus_effort():
    resolve = module["resolve_model_and_effort"]
    model, effort = resolve("gemini-4-hydrogen-medium", "high")
    assert model == "gemini-4-hydrogen"
    assert effort == "high"
    model2, effort2 = resolve("gemini-4-hydrogen", "xhigh")
    assert model2 == "gemini-4-hydrogen"
    assert effort2 == "xhigh"


def test_claude_strips_effort_flag():
    resolve = module["resolve_model_and_effort"]
    model, effort = resolve("claude-sonnet-4-6", "high")
    assert model == "claude-sonnet-4-6"
    assert effort is None


def test_audit_self_contained(tmp_path: Path):
    # Empty hermes home → contract still green, no plugins
    home = tmp_path / "hermes"
    home.mkdir()
    report = module["audit"](hermes_home=home)
    assert report["contract"]["ok"] is True
    assert report["plugins"] == []
    assert report["overall"] in {"ok_no_plugin", "ok"}


def test_apply_writes_models(tmp_path: Path):
    home = tmp_path / "hermes"
    plugin = (
        home
        / "runtime"
        / "provider-plugins"
        / "owned-test"
        / "antigravity-oauth"
    )
    plugin.mkdir(parents=True)
    target = plugin / "models.py"
    target.write_text("# stale models.py\ndef resolve_model_and_effort(m, e=None):\n    return m, e\n", encoding="utf-8")
    report = module["apply_fix"](hermes_home=home, dry_run=False)
    assert report["apply"]["ok"] is True
    assert report["apply"]["count"] == 1
    text = target.read_text(encoding="utf-8")
    assert "gemini-4-hydrogen" in text
    assert "_gemini_uses_cli_effort_flag" in text or "hydrogen" in text
    backup = target.with_suffix(".py.bak-antigravity-effort-guard")
    assert backup.is_file()
