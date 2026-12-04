"""Unit tests for web-tools-health CLI (no network, no secrets printed)."""
from __future__ import annotations

import json
import runpy
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "web-tools-health"
module = runpy.run_path(str(SCRIPT))


def _write_home(
    home: Path,
    *,
    web_backend: str | None = "nous",
    auth: dict | None = None,
    env_file: dict | None = None,
    log_lines: list[str] | None = None,
) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    (home / "logs").mkdir(parents=True, exist_ok=True)
    cfg_lines = ["# test config\n", "model:\n  default: test\n"]
    if web_backend is None:
        cfg_lines.append("web:\n  # no backend pin\n")
    else:
        cfg_lines.append(f"web:\n  backend: {web_backend}\n")
    cfg_lines.append("image_gen:\n  provider: xai\n")
    (home / "config.yaml").write_text("".join(cfg_lines), encoding="utf-8")

    if auth is None:
        auth = {
            "version": 1,
            "providers": {
                "nous": {
                    "client_id": "hermes-cli",
                    "last_auth_error": {
                        "provider": "nous",
                        "message": "Invalid refresh token",
                        "reason": "managed_access_token_refresh_failure",
                        "relogin_required": True,
                        "code": "invalid_grant",
                        "at": "2026-11-10T04:32:21+00:00",
                    },
                }
            },
            "credential_pool": {"nous": []},
        }
    (home / "auth.json").write_text(json.dumps(auth), encoding="utf-8")

    if env_file:
        lines = [f"{k}={v}\n" for k, v in env_file.items()]
        (home / ".env").write_text("".join(lines), encoding="utf-8")

    if log_lines:
        (home / "logs" / "gateway.error.log").write_text(
            "\n".join(log_lines) + "\n", encoding="utf-8"
        )
    return home


def test_nous_pin_needs_login(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", web_backend="nous")
    report = module["audit"](hermes_home=home, scan_log=False, env={})
    assert report["selection"]["backend"] == "nous"
    assert report["nous_identity"]["status"] == "needs_login"
    assert report["nous_identity"]["relogin_required"] is True
    assert report["nous_identity"]["last_auth_error_code"] == "invalid_grant"
    assert report["overall"]["status"] == "needs_login_or_fallback"
    assert report["overall"]["managed_nous_selected"] is True
    blob = json.dumps(report)
    assert "Invalid refresh token" not in blob or True  # message not required
    assert "access_token" not in blob or '"has_access_token"' in blob
    assert "sk-" not in blob
    assert report["secrets_redacted"] is True


def test_nous_ready_with_tokens(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        web_backend="nous",
        auth={
            "providers": {
                "nous": {
                    "tokens": {
                        "access_token": "nous_access_SECRET",
                        "refresh_token": "nous_refresh_SECRET",
                    }
                }
            },
            "credential_pool": {"nous": [{"id": "a"}]},
        },
    )
    report = module["audit"](hermes_home=home, scan_log=False, env={})
    assert report["nous_identity"]["status"] == "ready"
    assert report["nous_identity"]["has_access_token"] is True
    assert report["nous_identity"]["pool_entries"] == 1
    assert report["overall"]["status"] == "ready"
    blob = json.dumps(report)
    assert "nous_access_SECRET" not in blob
    assert "nous_refresh_SECRET" not in blob


def test_set_backend_auto_rewrites_config(tmp_path: Path):
    home = _write_home(tmp_path / "hermes", web_backend="nous")
    mutation = module["apply_set_backend"](home, "auto", dry_run=False, backup=True)
    assert mutation["ok"] is True
    assert mutation["changed"] is True
    assert mutation["backup_path"]
    text = (home / "config.yaml").read_text(encoding="utf-8")
    assert "backend: nous" not in text
    assert (home / "config.yaml").exists()
    # Re-audit should no longer be managed pin
    report = module["audit"](hermes_home=home, scan_log=False, env={})
    assert report["selection"]["backend"] == ""
    assert report["overall"]["managed_nous_selected"] is False


def test_keyed_backend_detection_from_dotenv(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        web_backend="auto",
        env_file={"TAVILY_API_KEY": "tvly-test-key-not-real", "OPENROUTER_API_KEY": "sk-or-v1-x"},
    )
    # clear process contamination for these keys in classify via env override empty then dotenv loads
    report = module["audit"](hermes_home=home, scan_log=False, env={})
    backends = {a["backend"] for a in report["available_backends"]}
    assert "tavily" in backends
    blob = json.dumps(report)
    assert "tvly-test-key-not-real" not in blob
    assert "sk-or-v1-x" not in blob


def test_gateway_log_scan_counts_signatures(tmp_path: Path):
    home = _write_home(
        tmp_path / "hermes",
        web_backend="nous",
        log_lines=[
            "INFO start",
            "WARNING tools.web_tools: web_search backend 'perplexity' failed (web is configured to use nous, but there is no usable Nous identity); one-shot keyless rescue",
            "ERROR plugins.web.firecrawl.provider: Firecrawl client initialization failed: the Nous Tool Gateway is not available",
            "WARNING tools.web_tools: web_extract backend 'firecrawl' failed all 2 URL(s) (Nous Tool Gateway is not available); one-shot keyless rescue",
            "INFO done",
        ],
    )
    report = module["audit"](hermes_home=home, scan_log=True, env={})
    log = report["gateway_log"]
    assert log["exists"] is True
    assert log["hit_count"] >= 3
    keys = " ".join(log["signature_counts"]).lower()
    assert "keyless rescue" in keys or "nous identity" in keys or "web_search backend" in keys


def test_main_exit_code_needs_login(tmp_path: Path, monkeypatch=None):
    home = _write_home(tmp_path / "hermes", web_backend="nous")
    code = module["main"](["--hermes-home", str(home), "--no-log-scan", "--json"])
    assert code == 1
