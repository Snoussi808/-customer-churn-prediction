"""
Unified project task runner for development, build, and production workflows.
Usage:
    python scripts/run.py <command>
Commands:
    download    - Ingest and verify the raw Telco Customer Churn dataset
    inspect     - Run Phase 1 data collection & understanding reports
    preprocess  - Run Phase 2 data cleaning, splitting, and preprocessing pipeline
    eda         - Run Phase 3 exploratory data analysis & generate visualizations
    test        - Run full pytest suite (Phases 0-3 + scripts)
    build       - Compile-check Python modules, validate pyproject.toml & entrypoints
    clean       - Remove Python build/cache artifacts (__pycache__, .pytest_cache, *.egg-info)
    dev         - Run inspect + preprocess + eda followed by the test suite
    prod        - Run end-to-end production pipeline (download -> inspect -> preprocess -> eda -> test)
"""

import argparse
import compileall
import importlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def cmd_download(force: bool = False) -> int:
    from src.data.download_data import main as download_main

    args = ["--force"] if force else []
    download_main(args)
    return 0


def cmd_inspect() -> int:
    from src.data.inspect_data import main as inspect_main

    inspect_main()
    return 0


def cmd_preprocess() -> int:
    from src.data.preprocess import main as preprocess_main

    preprocess_main()
    return 0


def cmd_eda() -> int:
    from src.data.eda import main as eda_main

    eda_main()
    return 0


def cmd_test() -> int:
    import pytest

    return int(pytest.main(["tests/", "-v"]))


def cmd_build() -> int:
    import tomllib

    pyproject_path = PROJECT_ROOT / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        meta = tomllib.load(f)

    project_meta = meta.get("project", {})
    scripts_meta = project_meta.get("scripts", {})
    if not project_meta or not scripts_meta:
        print("Invalid pyproject.toml: missing [project] or [project.scripts]", file=sys.stderr)
        return 1

    # Verify all declared CLI entrypoints resolve cleanly
    for script_name, target in scripts_meta.items():
        mod_name, attr_name = target.split(":", 1)
        mod = importlib.import_module(mod_name)
        if not callable(getattr(mod, attr_name, None)):
            print(f"Entrypoint {script_name} -> {target} is not callable", file=sys.stderr)
            return 1

    ok = True
    for folder in ["src", "scripts", "tests"]:
        target_dir = PROJECT_ROOT / folder
        if target_dir.exists():
            ok = compileall.compile_dir(str(target_dir), quiet=1) and ok
    if not ok:
        print("Build verification failed during compileall.", file=sys.stderr)
        return 1

    print(
        f"Build check PASSED for {project_meta['name']} v{project_meta['version']} "
        f"({len(scripts_meta)} CLI entrypoints verified)"
    )
    return 0


def cmd_clean() -> int:
    removed = 0
    for pattern in ("__pycache__", ".pytest_cache", "build", "dist", "*.egg-info"):
        for path in PROJECT_ROOT.rglob(pattern):
            if ".venv" in path.parts:
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
    print(f"Cleaned {removed} cache/build directories.")
    return 0


def cmd_dev() -> int:
    for step_fn in (cmd_inspect, cmd_preprocess, cmd_eda, cmd_test):
        rc = step_fn()
        if rc != 0:
            return rc
    return 0


def cmd_prod(force: bool = False) -> int:
    for step_fn in (lambda: cmd_download(force=force), cmd_inspect, cmd_preprocess, cmd_eda, cmd_test):
        rc = step_fn()
        if rc != 0:
            return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Customer Churn Prediction project runner")
    parser.add_argument(
        "command",
        choices=["download", "inspect", "preprocess", "eda", "test", "build", "clean", "dev", "prod"],
        help="Workflow command to execute",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download of raw dataset when running download/prod",
    )
    args = parser.parse_args(argv)

    dispatch = {
        "download": lambda: cmd_download(force=args.force),
        "inspect": cmd_inspect,
        "preprocess": cmd_preprocess,
        "eda": cmd_eda,
        "test": cmd_test,
        "build": cmd_build,
        "clean": cmd_clean,
        "dev": cmd_dev,
        "prod": lambda: cmd_prod(force=args.force),
    }
    return dispatch[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
