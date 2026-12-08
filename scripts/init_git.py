"""
Git repository initialization and commit helper using dulwich.
Safely initializes or opens the repository, stages all Phase 0 & Phase 1 tracked files,
and records a commit when staged changes exist.
"""

import sys
from pathlib import Path
from dulwich import porcelain
from dulwich.repo import Repo

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRACKED_FILES = [
    ".gitignore",
    "Makefile",
    "pyproject.toml",
    "requirements.txt",
    "README.md",
    "docs/project_charter.md",
    "docs/dataset_info.md",
    "docs/data_understanding_report.md",
    "docs/preprocessing_report.md",
    "docs/eda_report.md",
    "reports/phase1_data_profile.json",
    "reports/phase2_preprocessing_report.json",
    "reports/phase3_eda_summary.json",
    "reports/figures/01_churn_overview_and_demographics.png",
    "reports/figures/02_numerical_distributions_by_churn.png",
    "reports/figures/03_account_and_service_churn_rates.png",
    "reports/figures/04_correlation_and_segment_heatmap.png",
    "notebooks/01_data_collection_and_understanding.ipynb",
    "notebooks/03_exploratory_data_analysis.ipynb",
    "scripts/init_git.py",
    "scripts/run.py",
    "src/__init__.py",
    "src/config.py",
    "src/data/__init__.py",
    "src/data/download_data.py",
    "src/data/inspect_data.py",
    "src/data/preprocess.py",
    "src/data/eda.py",
    "src/features/__init__.py",
    "src/models/__init__.py",
    "src/api/__init__.py",
    "tests/__init__.py",
    "tests/test_environment.py",
    "tests/test_phase1_data_understanding.py",
    "tests/test_phase2_preprocessing.py",
    "tests/test_phase3_eda.py",
    "tests/test_scripts.py",
]


def get_or_init_repo(repo_path: Path = PROJECT_ROOT) -> Repo:
    """Open existing Git repository or initialize a new one."""
    if (repo_path / ".git").exists():
        return Repo(str(repo_path))

    print(f"Initializing Git repository at: {repo_path}")
    repo = porcelain.init(str(repo_path))
    config = repo.get_config()
    config.set((b"user",), b"name", b"ML Engineer")
    config.set((b"user",), b"email", b"ml-engineer@example.com")
    config.write_to_path()
    return repo


def stage_and_commit(message: str = "chore: update tracked project files") -> str | None:
    """Stage existing tracked files and commit if there are staged changes."""
    repo = get_or_init_repo()
    existing_files = [f for f in TRACKED_FILES if (PROJECT_ROOT / f).exists()]
    print(f"Staging {len(existing_files)} tracked project files...")
    porcelain.add(repo, paths=existing_files)

    status = porcelain.status(repo)
    if not any(status.staged.values()):
        print("No staged changes to commit.")
        return None

    commit_id = porcelain.commit(
        repo,
        message=message.encode("utf-8"),
        author=b"ML Engineer <ml-engineer@example.com>",
        committer=b"ML Engineer <ml-engineer@example.com>",
    )
    decoded = commit_id.decode("ascii") if isinstance(commit_id, bytes) else commit_id
    print(f"Commit created: {decoded}")
    return decoded


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "chore: sync project scripts and Phase 1 artifacts"
    stage_and_commit(msg)
