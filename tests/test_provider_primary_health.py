"""Unit tests for provider-primary-health (no network, no secrets)."""
from __future__ import annotations

import json
import runpy
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "provider-primary-health"
module = runpy.run_path(str(SCRIPT))


def _write_home(
    home: Path,
    *,
    model: str = "gemini-4-hydrogen-medium",
    provider: str = "antigravity-oauth",
    fallbacks: list[dict] | None = None,
    log_lines: list[str] | None = None,
    extra_model_yaml: str = "",
) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    (home / "logs").mkdir(parents=True, exist_ok=True)
    if fallbacks is None:
        fallbacks = [
            {"model": "grok-composer-2.5-fast", "provider": "xai-oauth"},
            {"model": "anthropic/claude-sonnet-4.6", "provider": "openrouter"},
        ]
    fb_yaml = "fallback_providers:\n"
    for fb in fallbacks:
        fb_yaml += f"  - model: {fb['model']}\n    provider: {fb['provider']}\n"
        if fb.get("key_env"):
            fb_yaml += f"    key_env: {fb['key_env']}\n"
    cfg = (
        "# test config\n"
        f"model:\n  default: {model}\n  provider: {provider}\n"
        f"{extra_model_yaml}"
        "providers:\n  antigravity-oauth:\n    request_timeout_seconds: 45\n"
        f"{fb_yaml}"
        "web:\n  # none\n"
    )
    (home / "config.yaml").write_text(cfg, encoding="utf-8")
    if log_lines:
        (home / "logs" / "gateway.error.log").write_text(
            "\n".join(log_lines) + "\n", encoding="utf-8"
        )
    return home


SAMPLE_LOG = [
    "2026-12-04 18:45:15,904 WARNING run_agent: OpenAI client aborted (stale_call_kill, shared=False, tcp_force_closed=0, deferred_close=stranger_thread) thread=direct-api-stale-watchdog:1 provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium — no sockets found",
    "2026-12-04 18:45:45,185 WARNING agent.conversation_loop: API call failed (attempt 1/1) error_type=TimeoutError thread=t1 provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium summary=Non-streaming API call timed out after 70s with no response (threshold: 45s)",
    "2026-12-04 18:45:45,295 ⚠️ Model fallback: gemini-4-hydrogen-medium via antigravity-oauth could not respond (request timeout: Non-streaming API call timed out after 70s with no response (threshold: 45s)); using grok-composer-2.5-fast via xai-oauth.",
    "2026-12-04 19:45:19,193 WARNING run_agent: OpenAI client aborted (stale_call_kill, shared=False) thread=x provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium — no sockets",
    "2026-12-04 19:45:45,185 WARNING agent.conversation_loop: API call failed (attempt 1/1) error_type=TimeoutError thread=t2 provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium summary=timed out",
    "2026-12-04 19:45:45,295 ⚠️ Model fallback: gemini-4-hydrogen-medium via antigravity-oauth could not respond (request timeout: timed out); using grok-composer-2.5-fast via xai-oauth.",
    "2026-12-04 22:13:16,863 WARNING run_agent: OpenAI client aborted (stale_call_kill, shared=False) thread=y provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium — no sockets",
    "2026-12-04 22:13:35,005 WARNING agent.conversation_loop: API call failed (attempt 1/1) error_type=TimeoutError thread=t3 provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium summary=timed out",
    "2026-12-04 22:13:35,077 ⚠️ Model fallback: gemini-4-hydrogen-medium via antigravity-oauth could not respond (request timeout: Non-streaming API call timed out after 63s); using grok-composer-2.5-fast via xai-oauth.",
    # noise that must not count
    "2026-12-04 18:03:01,045 WARNING hermes_plugins: [Telegram] Error: <TimeoutError>",
    "2026-12-04 12:00:00,000 ⚠️ Model fallback: other-model via other-provider could not respond (request timeout: x); using z via w.",
]


def test_chronic_timeout_detected(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=SAMPLE_LOG)
    report = module["audit"](
        hermes_home=home,
        window_hours=48.0,
        min_fallbacks=3,
        min_timeouts=5,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["selection"]["model"] == "gemini-4-hydrogen-medium"
    assert report["selection"]["provider"] == "antigravity-oauth"
    assert report["summary"]["fallback_count"] == 3
    assert report["summary"]["timeout_or_stale"] >= 5
    assert report["overall"]["status"] == "chronic_timeout"
    assert report["overall"]["chronic"] is True
    assert report["overall"]["recommend"] == "demote_to_fallback"
    assert report["overall"]["demote_target"]["model"] == "grok-composer-2.5-fast"
    blob = json.dumps(report)
    assert "sk-" not in blob
    assert "access_token" not in blob
    assert report["secrets_redacted"] is True


def test_healthy_when_no_hits(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=["2026-12-04 10:00:00,000 INFO ok\n"])
    report = module["audit"](
        hermes_home=home,
        window_hours=12.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["overall"]["status"] == "healthy"
    assert report["summary"]["total_hits"] == 0


def test_ignores_unrelated_fallback(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        log_lines=[
            "2026-12-04 22:00:00,000 ⚠️ Model fallback: totally-other via openrouter could not respond (request timeout: x); using a via b.",
        ],
    )
    report = module["audit"](
        hermes_home=home,
        window_hours=12.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["summary"]["fallback_count"] == 0
    assert report["overall"]["status"] == "healthy"


def test_demote_to_fallback_rewrites_config(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=SAMPLE_LOG)
    # dry-run first
    rc = module["main"](
        [
            "--hermes-home",
            str(home),
            "--window-hours",
            "48",
            "--demote-to-fallback",
            "--dry-run",
            "--json",
        ]
    )
    # apply without hermes CLI (isolated temp home)
    action = module["apply_primary"](
        home,
        model="grok-composer-2.5-fast",
        provider="xai-oauth",
        dry_run=False,
        prefer_hermes_cli=False,
    )
    assert action["ok"] is True
    assert action["verify_ok"] is True
    assert action["backup"] and Path(action["backup"]).is_file()
    assert action["method"] in ("textual", "textual_after_cli_fail", "textual_verify_repair")
    sel = module["read_primary_selection"](home)
    assert sel.model == "grok-composer-2.5-fast"
    assert sel.provider == "xai-oauth"
    # backup retains old primary
    bak = Path(action["backup"]).read_text(encoding="utf-8")
    assert "gemini-4-hydrogen-medium" in bak
    assert "antigravity-oauth" in bak
    # exit code path for ok_after_demote
    report = {
        "overall": {"status": "ok_after_demote"},
        "action": {"verify_ok": True},
    }
    assert module["exit_code_for"](report) == 0
    assert rc in (0, 1)  # dry-run still chronic until action applied in main


def test_models_match_effort_suffix():
    assert module["models_match"]("gemini-4-hydrogen-medium", "gemini-4-hydrogen")
    assert module["models_match"]("gemini-4-hydrogen-high", "gemini-4-hydrogen-medium")
    assert not module["models_match"]("gemini-4-hydrogen", "claude-sonnet-4-6")


def test_classify_reason_buckets():
    assert module["classify_reason"]("request timeout: Non-streaming") == "timeout"
    assert module["classify_reason"]("authentication failed or timed out") == "auth"
    assert module["classify_reason"]("billing or quota exhausted: HTTP 402") == "quota"
    assert module["classify_reason"]("invalid model selection") == "invalid_model"


def test_misconfigured_without_model(tmp_path: Path):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "logs").mkdir()
    (home / "config.yaml").write_text("web:\n  backend: auto\n", encoding="utf-8")
    report = module["audit"](hermes_home=home, scan_log=False)
    assert report["overall"]["status"] == "misconfigured"
    assert module["exit_code_for"](report) == 2


def test_replace_preserves_surrounding(tmp_path: Path):
    home = _write_home(tmp_path / "h")
    cfg = home / "config.yaml"
    original = cfg.read_text(encoding="utf-8")
    updated = module["_replace_model_keys"](
        original, model="grok-composer-2.5-fast", provider="xai-oauth"
    )
    assert "default: grok-composer-2.5-fast" in updated
    assert "provider: xai-oauth" in updated
    assert "fallback_providers:" in updated
    assert "request_timeout_seconds: 45" in updated


def test_write_and_read_primary_pin(tmp_path: Path):
    home = _write_home(tmp_path / "hermes")
    pin = module["write_primary_pin"](
        home,
        model="grok-composer-2.5-fast",
        provider="xai-oauth",
        reason="unit-test pin",
        backup=None,
    )
    assert pin["desired_model"] == "grok-composer-2.5-fast"
    assert (home / "state" / "PROVIDER_PRIMARY_PIN.json").is_file()
    loaded = module["read_primary_pin"](home)
    assert loaded is not None
    assert loaded["desired_provider"] == "xai-oauth"


def test_pin_drift_and_enforce(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        model="gemini-4-hydrogen-medium",
        provider="antigravity-oauth",
        log_lines=["2026-12-04 10:00:00,000 INFO ok"],
    )
    module["write_primary_pin"](
        home,
        model="grok-composer-2.5-fast",
        provider="xai-oauth",
        reason="sticky",
    )
    report = module["audit"](
        hermes_home=home,
        window_hours=12.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["pin"]["drift"] is True
    assert report["overall"]["status"] == "pin_drift"
    assert report["overall"]["recommend"] == "enforce_pin"
    action = module["apply_primary"](
        home,
        model="grok-composer-2.5-fast",
        provider="xai-oauth",
        dry_run=False,
        prefer_hermes_cli=False,
        pin_reason="enforce unit",
    )
    assert action["verify_ok"] is True
    assert action.get("pin")
    sel = module["read_primary_selection"](home)
    assert sel.model == "grok-composer-2.5-fast"
    assert sel.provider == "xai-oauth"
    report2 = module["audit"](hermes_home=home, scan_log=False)
    assert report2["pin"]["drift"] is False
    assert module["exit_code_for"]({"overall": {"status": "pin_drift"}, "action": {"verify_ok": True}}) == 0
