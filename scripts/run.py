"""
Unified project task runner for development, build, and production workflows.
Usage:
    python scripts/run.py <command>
Commands:
    download    - Ingest and verify the raw Telco Customer Churn dataset
    inspect     - Run Phase 1 data collection & understanding reports
    preprocess  - Run Phase 2 data cleaning, splitting, and preprocessing pipeline
    test        - Run full pytest suite (Phase 0 + Phase 1 + Phase 2)
    build       - Compile-check all Python modules and validate packaging config
    dev         - Run inspect + preprocess followed by the test suite
    prod        - Run end-to-end production pipeline (download -> inspect -> preprocess -> test)
"""

import argparse
import compileall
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


def cmd_test() -> int:
    import pytest

    return int(pytest.main(["tests/", "-v"]))


def cmd_build() -> int:
    import tomllib

    pyproject_path = PROJECT_ROOT / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        meta = tomllib.load(f)
    assert "project" in meta and "scripts" in meta["project"], "Invalid pyproject.toml"

    ok = True
    for folder in ["src", "scripts", "tests"]:
        target = PROJECT_ROOT / folder
        if target.exists():
            ok = compileall.compile_dir(str(target), quiet=1) and ok
    if not ok:
        print("Build verification failed during compileall.", file=sys.stderr)
        return 1
    print(f"Build check PASSED for {meta['project']['name']} v{meta['project']['version']}")
    return 0


def cmd_dev() -> int:
    for step_fn in (cmd_inspect, cmd_preprocess, cmd_test):
        rc = step_fn()
        if rc != 0:
            return rc
    return 0


def cmd_prod(force: bool = False) -> int:
    for step_fn in (lambda: cmd_download(force=force), cmd_inspect, cmd_preprocess, cmd_test):
        rc = step_fn()
        if rc != 0:
            return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Customer Churn Prediction project runner")
    parser.add_argument(
        "command",
        choices=["download", "inspect", "preprocess", "test", "build", "dev", "prod"],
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
        "test": cmd_test,
        "build": cmd_build,
        "dev": cmd_dev,
        "prod": lambda: cmd_prod(force=args.force),
    }
    return dispatch[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
