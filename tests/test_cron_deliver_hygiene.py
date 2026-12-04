"""Unit tests for cron-deliver-hygiene (no network, no secrets)."""
from __future__ import annotations

import json
import runpy
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "cron-deliver-hygiene"
module = runpy.run_path(str(SCRIPT))


def _write_jobs(home: Path, jobs: list[dict]) -> Path:
    cron = home / "cron"
    cron.mkdir(parents=True, exist_ok=True)
    path = cron / "jobs.json"
    path.write_text(json.dumps({"jobs": jobs, "updated_at": "t0"}, indent=2) + "\n")
    return path


def test_detects_silent_alias(tmp_path: Path):
    home = tmp_path / "hermes"
    _write_jobs(
        home,
        [
            {
                "id": "a",
                "name": "spotify-health-playback-monitor",
                "deliver": "silent",
                "enabled": True,
                "last_status": "delivery_failed",
                "last_delivery_error": "no delivery target resolved for deliver=silent",
            },
            {
                "id": "b",
                "name": "good-local",
                "deliver": "local",
                "enabled": True,
                "last_status": "ok",
            },
            {
                "id": "c",
                "name": "whatsapp-job",
                "deliver": "whatsapp",
                "enabled": True,
            },
        ],
    )
    report = module["audit"](hermes_home=home)
    assert report["summary"]["total"] == 3
    assert report["summary"]["invalid"] == 1
    assert report["overall"]["status"] == "invalid_deliver_tokens"
    assert report["invalid"][0]["id"] == "a"
    blob = json.dumps(report)
    assert "sk-" not in blob
    assert report["secrets_redacted"] is True


def test_fix_rewrites_silent_to_local_and_clears_sticky(tmp_path: Path):
    home = tmp_path / "hermes"
    path = _write_jobs(
        home,
        [
            {
                "id": "s1",
                "name": "deunhinged-org-hourly-publisher",
                "deliver": "silent",
                "enabled": True,
                "last_status": "delivery_failed",
                "last_delivery_error": "no delivery target resolved for deliver=silent",
                "last_delivery_reached_none": True,
                "last_run_silent": False,
            },
            {
                "id": "s2",
                "name": "other",
                "deliver": "none",
                "failure_deliver": "off",
            },
        ],
    )
    action = module["apply_fix"](hermes_home=home, dry_run=False)
    assert action["ok"] is True
    assert action["verify_ok"] is True
    assert action["backup"]
    assert Path(action["backup"]).is_file()
    assert len(action["rewrites"]) >= 2

    data = json.loads(path.read_text())
    by_id = {j["id"]: j for j in data["jobs"]}
    assert by_id["s1"]["deliver"] == "local"
    assert by_id["s1"]["last_status"] == "ok"
    assert by_id["s1"]["last_delivery_error"] is None
    assert by_id["s2"]["deliver"] == "local"
    assert by_id["s2"]["failure_deliver"] == "local"

    after = module["audit"](hermes_home=home)
    assert after["overall"]["status"] == "clean"
    assert after["summary"]["invalid"] == 0


def test_dry_run_does_not_write(tmp_path: Path):
    home = tmp_path / "hermes"
    path = _write_jobs(
        home,
        [{"id": "x", "name": "x", "deliver": "silent"}],
    )
    before = path.read_text()
    action = module["apply_fix"](hermes_home=home, dry_run=True)
    assert action["ok"] is True
    assert action["dry_run"] is True
    assert path.read_text() == before
    assert any(r["to"] == "local" for r in action["rewrites"])


def test_clean_when_only_local_and_whatsapp(tmp_path: Path):
    home = tmp_path / "hermes"
    _write_jobs(
        home,
        [
            {"id": "1", "deliver": "local"},
            {"id": "2", "deliver": "whatsapp"},
            {"id": "3", "deliver": "origin"},
        ],
    )
    report = module["audit"](hermes_home=home)
    assert report["overall"]["status"] == "clean"
    assert report["summary"]["invalid"] == 0


def test_missing_jobs_file(tmp_path: Path):
    home = tmp_path / "empty"
    home.mkdir()
    report = module["audit"](hermes_home=home)
    assert report["overall"]["status"] == "missing_jobs_file"


def test_main_exit_codes(tmp_path: Path, capsys):
    home = tmp_path / "hermes"
    _write_jobs(home, [{"id": "bad", "deliver": "silent"}])
    rc = module["main"](["--hermes-home", str(home), "--json"])
    assert rc == 1
    rc2 = module["main"](["--hermes-home", str(home), "--fix", "--json"])
    assert rc2 == 0
    out = capsys.readouterr().out
    assert "silent" in out or "local" in out
    final = module["audit"](hermes_home=home)
    assert final["overall"]["status"] == "clean"


def test_is_invalid_helpers():
    assert module["is_invalid_silent_alias"]("silent") is True
    assert module["is_invalid_silent_alias"]("SILENT") is True
    assert module["is_invalid_silent_alias"]("local") is False
    assert module["is_invalid_silent_alias"]("whatsapp") is False
    assert module["is_invalid_silent_alias"](None) is False
    assert module["is_invalid_silent_alias"](["silent", "none"]) is True
    assert module["is_invalid_silent_alias"](["silent", "whatsapp"]) is False
