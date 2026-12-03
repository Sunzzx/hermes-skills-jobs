import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "skill-shadow-auditor"
module = runpy.run_path(str(SCRIPT))


def test_detects_self_referential_skills_symlink(tmp_path: Path):
    root = tmp_path / "skills"
    skill_dir = root / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo.\n---\n\n# Demo\n",
        encoding="utf-8",
    )
    nested = root / "skills"
    nested.symlink_to(root)

    report = module["audit"]([("local", root)])
    assert report["summary"]["safe_fix_candidates"] == 1
    issue = report["self_referential_skills_symlinks"][0]
    assert issue["issue"] == "self_referential_skills_symlink"
    assert issue["safe_to_remove"] is True
    # Nested path must not explode into infinite SKILL.md discovery.
    assert report["scanned_skill_files"] == 1


def test_shadow_collision_prefers_local_over_external(tmp_path: Path):
    local = tmp_path / "local"
    external = tmp_path / "external"
    for root, body in (
        (local, "---\nname: shared-skill\ndescription: Local.\n---\n"),
        (external, "---\nname: shared-skill\ndescription: External.\n---\n"),
    ):
        skill = root / "shared-skill"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(body + "\n# Shared\n", encoding="utf-8")

    report = module["audit"]([("local", local), ("external", external)])
    assert report["summary"]["shadow_collisions"] == 1
    shadow = report["shadow_collisions"][0]
    assert shadow["name"] == "shared-skill"
    assert shadow["winner"]["kind"] == "local"
    assert shadow["shadowed"][0]["kind"] == "external"


def test_nested_skills_path_helper():
    nested = Path("/Users/x/.agents/skills/superpowers/skills/skills/demo/SKILL.md")
    assert module["is_nested_skills_path"](nested) is True
    assert module["nested_skills_depth"](nested) >= 2
    clean = Path("/Users/x/.hermes/skills/software-development/demo/SKILL.md")
    assert module["is_nested_skills_path"](clean) is False


def test_safe_fix_removes_only_self_symlink(tmp_path: Path):
    root = tmp_path / "skills"
    skill_dir = root / "keep-me"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: keep-me\ndescription: Keep.\n---\n\n# Keep\n",
        encoding="utf-8",
    )
    loop = root / "skills"
    loop.symlink_to(root)
    other = root / "notes.txt"
    other.write_text("leave me", encoding="utf-8")

    report = module["audit"]([("external", root)])
    actions = module["apply_safe_fixes"](report, dry_run=False)
    assert actions and actions[0]["removed"] is True
    assert not loop.exists()
    assert (skill_dir / "SKILL.md").exists()
    assert other.read_text(encoding="utf-8") == "leave me"

    cleaned = module["audit"]([("external", root)])
    assert cleaned["summary"]["safe_fix_candidates"] == 0
    assert cleaned["scanned_skill_files"] == 1


def test_cli_json_and_dry_run(tmp_path: Path):
    root = tmp_path / "skills"
    skill = root / "cli-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: cli-skill\ndescription: CLI.\n---\n\n# CLI\n",
        encoding="utf-8",
    )
    (root / "skills").symlink_to(root)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", f"local={root}", "--json"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1  # pollution present
    payload = json.loads(result.stdout)
    assert payload["summary"]["safe_fix_candidates"] == 1

    dry = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", f"local={root}", "--fix", "--dry-run"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert dry.returncode == 1
    assert "would remove" in dry.stdout
    assert (root / "skills").is_symlink()
