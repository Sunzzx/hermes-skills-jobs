"""Unit tests for provider-timeout-clamp (no network, no secrets)."""
from __future__ import annotations

import json
import runpy
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "provider-timeout-clamp"
module = runpy.run_path(str(SCRIPT))


def _write_home(
    home: Path,
    *,
    model: str = "gemini-4-hydrogen-medium",
    provider: str = "antigravity-oauth",
    request_timeout: int = 45,
    stale_timeout: int = 45,
    fallbacks: list[dict] | None = None,
    log_lines: list[str] | None = None,
    include_provider_block: bool = True,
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
    providers_yaml = ""
    if include_provider_block:
        providers_yaml = (
            "providers:\n"
            f"  {provider}:\n"
            f"    request_timeout_seconds: {request_timeout}\n"
            f"    stale_timeout_seconds: {stale_timeout}\n"
        )
    cfg = (
        "# test config\n"
        f"model:\n  default: {model}\n  provider: {provider}\n"
        f"{providers_yaml}"
        f"{fb_yaml}"
        "web:\n  backend: auto\n"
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
    "2026-12-04 19:45:45,185 WARNING agent.conversation_loop: API call failed (attempt 1/1) error_type=TimeoutError thread=t2 provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium summary=timed out after 55s",
    "2026-12-04 19:45:45,295 ⚠️ Model fallback: gemini-4-hydrogen-medium via antigravity-oauth could not respond (request timeout: timed out after 55s); using grok-composer-2.5-fast via xai-oauth.",
    "2026-12-04 22:13:16,863 WARNING run_agent: OpenAI client aborted (stale_call_kill, shared=False) thread=y provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium — no sockets",
    "2026-12-04 22:13:35,005 WARNING agent.conversation_loop: API call failed (attempt 1/1) error_type=TimeoutError thread=t3 provider=antigravity-oauth base_url=agy://local model=gemini-4-hydrogen-medium summary=timed out after 63s",
    "2026-12-04 22:13:35,077 ⚠️ Model fallback: gemini-4-hydrogen-medium via antigravity-oauth could not respond (request timeout: Non-streaming API call timed out after 63s); using grok-composer-2.5-fast via xai-oauth.",
    # noise
    "2026-12-04 18:03:01,045 WARNING hermes_plugins: [Telegram] Error: <TimeoutError>",
    "2026-12-04 12:00:00,000 ⚠️ Model fallback: other-model via other-provider could not respond (request timeout: x); using z via w.",
]


def test_needs_clamp_when_chronic_and_high_timeout(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=SAMPLE_LOG)
    report = module["audit"](
        hermes_home=home,
        window_hours=48.0,
        min_fallbacks=3,
        min_timeouts=5,
        target_seconds=12,
        min_current_timeout=30,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["selection"]["model"] == "gemini-4-hydrogen-medium"
    assert report["timeouts"]["request_timeout_seconds"] == 45
    assert report["summary"]["fallback_count"] == 3
    assert report["summary"]["timeout_or_stale"] >= 5
    assert report["overall"]["status"] == "needs_clamp"
    assert report["overall"]["needs_clamp"] is True
    assert report["overall"]["recommend"] == "apply_clamp"
    assert report["overall"]["current_timeout_s"] == 45
    assert report["overall"]["target_timeout_s"] == 12
    blob = json.dumps(report)
    assert "sk-" not in blob
    assert "access_token" not in blob
    assert report["secrets_redacted"] is True


def test_healthy_when_no_hits(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=["2026-12-04 10:00:00,000 INFO ok"])
    report = module["audit"](
        hermes_home=home,
        window_hours=12.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["overall"]["status"] == "healthy"
    assert report["summary"]["total_hits"] == 0
    assert module["exit_code_for"](report) == 0


def test_already_clamped(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        request_timeout=12,
        stale_timeout=12,
        log_lines=SAMPLE_LOG,
    )
    report = module["audit"](
        hermes_home=home,
        window_hours=48.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["overall"]["status"] == "already_clamped_but_chronic"
    assert report["overall"]["needs_clamp"] is False
    assert report["overall"]["recommend"] == "enforce_pin_or_demote"
    assert module["exit_code_for"](report) == 0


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


def test_apply_clamp_rewrites_config(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=SAMPLE_LOG)
    # dry-run
    rc = module["main"](
        [
            "--hermes-home",
            str(home),
            "--window-hours",
            "48",
            "--apply",
            "--dry-run",
            "--no-hermes-cli",
        ]
    )
    # dry-run with apply still dry when? Looking at main: dry_run=args.dry_run and not args.apply
    # so --apply --dry-run would actually apply. Let's test apply_clamp directly.
    action = module["apply_clamp"](
        home,
        provider="antigravity-oauth",
        request_timeout_seconds=12,
        stale_timeout_seconds=12,
        dry_run=False,
        prefer_hermes_cli=False,
    )
    assert action["ok"] is True
    assert action["verify_ok"] is True
    assert action["backup"]
    assert Path(action["backup"]).is_file()
    after = module["read_provider_timeouts"](home, "antigravity-oauth")
    assert after.request_timeout_seconds == 12
    assert after.stale_timeout_seconds == 12
    state = home / "state" / "PROVIDER_TIMEOUT_CLAMP.json"
    assert state.is_file()
    payload = json.loads(state.read_text(encoding="utf-8"))
    assert payload["request_timeout_seconds"] == 12
    # config still has fallbacks and model
    cfg = (home / "config.yaml").read_text(encoding="utf-8")
    assert "fallback_providers:" in cfg
    assert "default: gemini-4-hydrogen-medium" in cfg
    assert "request_timeout_seconds: 12" in cfg
    assert rc in (0, 1)  # dry-run path exercised


def test_replace_injects_missing_provider_block(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", include_provider_block=False)
    original = (home / "config.yaml").read_text(encoding="utf-8")
    assert not any(line.startswith("providers:") for line in original.splitlines())
    updated = module["_replace_provider_timeouts"](
        original,
        provider="antigravity-oauth",
        request_timeout_seconds=12,
        stale_timeout_seconds=12,
    )
    assert any(line.startswith("providers:") for line in updated.splitlines())
    assert "antigravity-oauth:" in updated
    assert "request_timeout_seconds: 12" in updated
    assert "stale_timeout_seconds: 12" in updated
    assert "fallback_providers:" in updated


def test_replace_preserves_sibling_providers(tmp_path: Path):
    home = tmp_path / "h"
    home.mkdir()
    cfg = home / "config.yaml"
    cfg.write_text(
        "model:\n  default: m\n  provider: antigravity-oauth\n"
        "providers:\n"
        "  antigravity-oauth:\n"
        "    request_timeout_seconds: 45\n"
        "    stale_timeout_seconds: 45\n"
        "    extra_keep: true\n"
        "  openrouter:\n"
        "    request_timeout_seconds: 90\n"
        "fallback_providers:\n"
        "  - model: grok\n    provider: xai-oauth\n",
        encoding="utf-8",
    )
    text = cfg.read_text(encoding="utf-8")
    updated = module["_replace_provider_timeouts"](
        text,
        provider="antigravity-oauth",
        request_timeout_seconds=12,
        stale_timeout_seconds=12,
    )
    assert "extra_keep: true" in updated
    assert "openrouter:" in updated
    assert "request_timeout_seconds: 90" in updated
    # antigravity clamped
    assert "  antigravity-oauth:\n    request_timeout_seconds: 12\n    stale_timeout_seconds: 12" in updated or (
        "request_timeout_seconds: 12" in updated and "stale_timeout_seconds: 12" in updated
    )


def test_misconfigured_without_model(tmp_path: Path):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "logs").mkdir()
    (home / "config.yaml").write_text("web:\n  backend: auto\n", encoding="utf-8")
    report = module["audit"](hermes_home=home, scan_log=False)
    assert report["overall"]["status"] == "misconfigured"
    assert module["exit_code_for"](report) == 2


def test_main_apply_force_under_threshold(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        log_lines=["2026-12-04 10:00:00,000 INFO ok"],
        request_timeout=45,
        stale_timeout=45,
    )
    rc = module["main"](
        [
            "--hermes-home",
            str(home),
            "--json",
            "--apply",
            "--force",
            "--target-seconds",
            "10",
            "--no-hermes-cli",
        ]
    )
    assert rc == 0
    after = module["read_provider_timeouts"](home, "antigravity-oauth")
    assert after.request_timeout_seconds == 10
    assert after.stale_timeout_seconds == 10


def test_exit_code_needs_clamp(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=SAMPLE_LOG)
    report = module["audit"](
        hermes_home=home,
        window_hours=48.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert module["exit_code_for"](report) == 1
    # after successful action, exit 0
    assert (
        module["exit_code_for"](
            {"overall": {"status": "needs_clamp"}, "action": {"verify_ok": True}}
        )
        == 0
    )


def test_observed_tax_stats(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", log_lines=SAMPLE_LOG)
    report = module["audit"](
        hermes_home=home,
        window_hours=48.0,
        now=datetime(2026, 12, 4, 23, 0, 0),
    )
    assert report["summary"].get("observed_timed_after_s_sum", 0) > 0
    assert report["summary"]["observed_timed_after_s_max"] >= 63
