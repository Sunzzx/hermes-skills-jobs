import runpy
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).parents[1] / "bin" / "gateway-log-triage"
module = runpy.run_path(str(SCRIPT))

def test_collapses_repeated_oauth_and_masks_volatile_ids():
    lines = [
        "2026-12-03 16:00:00,001 ERROR MCP OAuth requires browser authorization but no interactive session is available thread=abc123",
        "2026-12-03 16:01:00,001 ERROR MCP OAuth requires browser authorization but no interactive session is available thread=xyz789",
        "2026-12-03 16:02:00,001 WARNING tools.mcp.client: MCP OAuth setup failed for 'canva'",
    ]
    report = module["analyze"](lines)
    assert report["analyzed_events"] == 3
    assert report["unique_signatures"] == 2
    top = report["findings"][0]
    assert top["category"] == "mcp_oauth_noninteractive"
    assert top["count"] == 2
    assert "abc123" not in top["message"]

def test_provider_timeout_classification():
    report = module["analyze"](["WARNING API call stale for 45s thread=123456"])
    assert report["findings"][0]["category"] == "provider_stale_timeout"

def test_cli_json_stdin_and_invalid_limit():
    result = subprocess.run([sys.executable, str(SCRIPT), "-", "--json"], input="ERROR request failed\n", text=True, capture_output=True)
    assert result.returncode == 0
    assert '"analyzed_events": 1' in result.stdout
    invalid = subprocess.run([sys.executable, str(SCRIPT), "-", "--limit", "0"], input="", text=True, capture_output=True)
    assert invalid.returncode == 2
