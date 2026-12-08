"""
Project Scripts & Build Compatibility Test Suite.
Verifies CLI entrypoints, scripts/run.py commands, Makefile targets,
and git tracking list consistency across Phases 0-2.
"""

import importlib
import tomllib

from src.config import PROJECT_ROOT


def test_pyproject_entrypoints_are_valid():
    """Verify all [project.scripts] entrypoints in pyproject.toml import cleanly."""
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
        meta = tomllib.load(f)

    scripts = meta["project"]["scripts"]
    for expected in ("churn-download", "churn-inspect", "churn-preprocess", "churn-eda"):
        assert expected in scripts, f"Missing CLI entrypoint: {expected}"
        mod_name, attr_name = scripts[expected].split(":", 1)
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, attr_name))


def test_run_script_build_and_pipeline_commands():
    """Verify scripts/run.py build and pipeline subcommands succeed."""
    from scripts.run import cmd_build, cmd_download, cmd_eda, cmd_inspect, cmd_preprocess

    assert cmd_build() == 0
    assert cmd_download(force=False) == 0
    assert cmd_inspect() == 0
    assert cmd_preprocess() == 0
    assert cmd_eda() == 0


def test_makefile_targets_present():
    """Verify Makefile defines all expected dev, build, and prod targets."""
    makefile_text = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("download:", "inspect:", "preprocess:", "eda:", "test:", "build:", "clean:", "dev:", "prod:"):
        assert target in makefile_text, f"Missing Makefile target: {target}"


def test_init_git_tracked_files_exist():
    """Verify all files listed in scripts/init_git.py TRACKED_FILES exist on disk."""
    from scripts.init_git import TRACKED_FILES

    missing = [rel for rel in TRACKED_FILES if not (PROJECT_ROOT / rel).exists()]
    assert not missing, f"Missing tracked files referenced in init_git.py: {missing}"
