import json
import runpy
import time
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "mcp-oauth-health"
module = runpy.run_path(str(SCRIPT))


def _write_config(home: Path, servers: dict) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    cfg = home / "config.yaml"
    lines = ["mcp_servers:"]
    for name, conf in servers.items():
        lines.append(f"  {name}:")
        for key, value in conf.items():
            if isinstance(value, bool):
                lines.append(f"    {key}: {'true' if value else 'false'}")
            else:
                lines.append(f"    {key}: {value}")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def _write_tokens(token_dir: Path, server: str, payload: dict | None = None, client: bool = False) -> None:
    token_dir.mkdir(parents=True, exist_ok=True)
    if payload is not None:
        (token_dir / f"{server}.json").write_text(json.dumps(payload), encoding="utf-8")
    if client:
        (token_dir / f"{server}.client.json").write_text(
            json.dumps({"client_id": "cid", "issuer": "https://example.test"}),
            encoding="utf-8",
        )


def test_classifies_needs_login_client_only(tmp_path: Path):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    _write_config(
        home,
        {
            "canva": {"url": "https://mcp.canva.com/mcp", "auth": "oauth", "enabled": True},
            "rea": {"command": "rea", "enabled": True},
        },
    )
    _write_tokens(tokens, "canva", payload=None, client=True)

    report = module["audit"](hermes_home=home, now=1_700_000_000.0)
    by_name = {s["name"]: s for s in report["servers"]}
    assert by_name["canva"]["status"] == "needs_login"
    assert by_name["rea"]["status"] == "stdio_local"
    assert "canva" in report["summary"]["needs_login"]
    assert report["summary"]["login_commands"] == ["hermes mcp login canva"]
    # No raw secret values in report JSON surface
    blob = json.dumps(report)
    assert "Bearer" not in blob
    assert '"access_token":' not in blob
    assert '"refresh_token":' not in blob
    assert "has_access_token" in blob


def test_ready_and_refreshable(tmp_path: Path):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    now = 1_700_000_000.0
    _write_config(
        home,
        {
            "supabase": {"url": "https://mcp.supabase.com/mcp", "auth": "oauth", "enabled": True},
            "vercel": {"url": "https://mcp.vercel.com", "auth": "oauth", "enabled": True},
        },
    )
    _write_tokens(
        tokens,
        "supabase",
        {
            "access_token": "sbp_live_xxx",
            "refresh_token": "r1",
            "expires_at": now + 3600,
            "token_type": "Bearer",
        },
    )
    _write_tokens(
        tokens,
        "vercel",
        {
            "access_token": "vca_old",
            "refresh_token": "vcr_old",
            "expires_at": now - 60,
            "token_type": "Bearer",
        },
    )

    report = module["audit"](hermes_home=home, now=now, skew_seconds=120)
    by_name = {s["name"]: s for s in report["servers"]}
    assert by_name["supabase"]["status"] == "ready"
    assert by_name["vercel"]["status"] == "refreshable"
    assert "vercel" in report["summary"]["refreshable"]
    assert report["summary"]["needs_login"] == []


def test_clear_stale_locks_only(tmp_path: Path):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    tokens.mkdir(parents=True)
    _write_config(home, {"x": {"url": "https://example", "auth": "oauth", "enabled": True}})
    stale = tokens / "vercel.json.refresh.lock"
    fresh = tokens / "supabase.json.refresh.lock"
    keep = tokens / "vercel.json"
    stale.write_text("", encoding="utf-8")
    # Make fresh lock recent and non-empty so it is kept.
    fresh.write_text("busy", encoding="utf-8")
    keep.write_text(json.dumps({"access_token": "a", "expires_at": time.time() + 9999}), encoding="utf-8")
    # Age the stale lock.
    old = time.time() - 7200
    import os

    os.utime(stale, (old, old))

    report = module["audit"](hermes_home=home)
    actions = module["clear_stale_locks"](report, dry_run=False)
    removed_paths = {a["path"] for a in actions if a.get("removed")}
    assert str(stale) in removed_paths
    assert fresh.exists()
    assert keep.exists()
    assert not stale.exists()


def test_token_freshness_helpers():
    now = 1000.0
    assert module["classify_token_freshness"](None, now=now) == "missing"
    assert (
        module["classify_token_freshness"](
            {"access_token": "a", "expires_at": 900},
            now=now,
            skew_seconds=0,
        )
        == "access_expired"
    )
    assert (
        module["classify_token_freshness"](
            {"access_token": "a", "expires_at": 2000},
            now=now,
            skew_seconds=0,
        )
        == "access_valid"
    )


def test_main_json_exit_code(tmp_path: Path, capsys=None):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    _write_config(
        home,
        {"canva": {"url": "https://mcp.canva.com/mcp", "auth": "oauth", "enabled": True}},
    )
    _write_tokens(tokens, "canva", client=True)
    code = module["main"](["--hermes-home", str(home), "--json"])
    assert code == 1


def test_park_needs_login_flips_enabled(tmp_path: Path):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    _write_config(
        home,
        {
            "canva": {"url": "https://mcp.canva.com/mcp", "auth": "oauth", "enabled": True},
            "github": {"command": "npx", "enabled": True},
            "supabase": {"url": "https://mcp.supabase.com/mcp", "auth": "oauth", "enabled": True},
        },
    )
    _write_tokens(tokens, "canva", client=True)
    _write_tokens(
        tokens,
        "supabase",
        {
            "access_token": "sbp_live_xxx",
            "refresh_token": "r1",
            "expires_at": time.time() + 9999,
            "token_type": "Bearer",
        },
    )
    report = module["audit"](hermes_home=home)
    assert report["summary"]["needs_login"] == ["canva"]
    result = module["park_needs_login_servers"](report, dry_run=False)
    assert result["written"] is True
    assert result["parked"] == ["canva"]
    assert result["backup_path"]
    assert Path(result["backup_path"]).exists()
    # github and supabase untouched
    text = (home / "config.yaml").read_text(encoding="utf-8")
    assert "  canva:\n    url: https://mcp.canva.com/mcp\n    auth: oauth\n    enabled: false\n" in text
    assert "  github:\n    command: npx\n    enabled: true\n" in text
    reaudit = module["audit"](hermes_home=home)
    assert reaudit["summary"]["needs_login"] == []
    by_name = {s["name"]: s for s in reaudit["servers"]}
    assert by_name["canva"]["status"] == "disabled"
    assert by_name["supabase"]["status"] == "ready"


def test_park_dry_run_no_write(tmp_path: Path):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    _write_config(
        home,
        {"canva": {"url": "https://mcp.canva.com/mcp", "auth": "oauth", "enabled": True}},
    )
    _write_tokens(tokens, "canva", client=True)
    before = (home / "config.yaml").read_text(encoding="utf-8")
    report = module["audit"](hermes_home=home)
    result = module["park_needs_login_servers"](report, dry_run=True)
    assert result["parked"] == ["canva"]
    assert result["written"] is False
    assert (home / "config.yaml").read_text(encoding="utf-8") == before


def test_park_also_refreshable_and_named(tmp_path: Path):
    home = tmp_path / "hermes"
    tokens = home / "mcp-tokens"
    now = 1_700_000_000.0
    _write_config(
        home,
        {
            "canva": {"url": "https://mcp.canva.com/mcp", "auth": "oauth", "enabled": True},
            "vercel": {"url": "https://mcp.vercel.com", "auth": "oauth", "enabled": True},
        },
    )
    _write_tokens(tokens, "canva", client=True)
    _write_tokens(
        tokens,
        "vercel",
        {
            "access_token": "old",
            "refresh_token": "r",
            "expires_at": now - 100,
            "token_type": "Bearer",
        },
    )
    report = module["audit"](hermes_home=home, now=now, skew_seconds=0)
    result = module["park_needs_login_servers"](
        report, dry_run=False, also_refreshable=True
    )
    assert set(result["parked"]) == {"canva", "vercel"}
    text = (home / "config.yaml").read_text(encoding="utf-8")
    assert "  canva:\n    url: https://mcp.canva.com/mcp\n    auth: oauth\n    enabled: false\n" in text
    assert "enabled: false" in text.split("vercel:")[1].split("canva:")[0] if "canva:" in text.split("vercel:")[1] else "enabled: false" in text.split("vercel:")[1]

