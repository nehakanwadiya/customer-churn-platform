"""Phase 1 gate: check that this machine is ready to run the project.

Run from the project root with the virtual environment active:

    python -m scripts.verify_setup

The exit code is 0 if every check passes and 1 otherwise.
"""

import importlib
import logging
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from src.utils.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

EXPECTED_PYTHON = (3, 12)

# Packages whose import name differs from their name on PyPI.
IMPORT_NAMES = {
    "scikit-learn": "sklearn",
    "imbalanced-learn": "imblearn",
    "PyYAML": "yaml",
}

EXPECTED_DIRS = (
    "api",
    "configs",
    "monitoring",
    "scripts",
    "src/data",
    "src/evaluation",
    "src/features",
    "src/models",
    "src/utils",
    "tests",
)

# None of these may ever reach GitHub.
MUST_BE_IGNORED = (
    ".venv/pyvenv.cfg",
    ".env",
    "data/raw/telco/example.csv",
    "data/raw/kkbox/example.csv",
    "data/processed/kkbox/example.parquet",
    "models/example.joblib",
)


def check_python() -> list[str]:
    """Check the interpreter version and that a virtual environment is active."""
    problems = []
    if sys.version_info[:2] != EXPECTED_PYTHON:
        problems.append(f"Python 3.12 expected, found {sys.version.split()[0]}")
    if sys.prefix == sys.base_prefix:
        problems.append("No virtual environment is active")
    return problems


def read_requirements() -> dict[str, str]:
    """Return {package: pinned version} from requirements.txt."""
    requirements = {}
    text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        requirement = line.split("#")[0].strip()
        if requirement:
            name, _, version = requirement.partition("==")
            requirements[name] = version
    return requirements


def check_packages() -> list[str]:
    """Check that each pinned package is installed, matches its pin and imports."""
    problems = []
    for name, pinned in read_requirements().items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name} is not installed")
            continue

        if installed != pinned:
            problems.append(f"{name}: {pinned} is pinned, {installed} is installed")

        try:
            importlib.import_module(IMPORT_NAMES.get(name, name))
        except Exception as error:  # A blocked DLL can raise almost any error type
            problems.append(f"{name} fails to import: {type(error).__name__}: {error}")
        else:
            logger.info("    %-18s %s", name, installed)
    return problems


def check_dependencies() -> list[str]:
    """Check that the installed packages are compatible with one another."""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True
    )
    return [] if result.returncode == 0 else result.stdout.strip().splitlines()


def check_structure() -> list[str]:
    """Check the config file, the project folders and the no-notebooks rule."""
    config = load_config()
    folders = [PROJECT_ROOT / name for name in EXPECTED_DIRS]
    folders += [resolve_path(path) for path in config["paths"].values()]
    for dataset in config["datasets"].values():
        folders += [resolve_path(dataset[key]) for key in ("raw_dir", "processed_dir")]

    problems = [f"Missing folder: {path}" for path in folders if not path.is_dir()]
    if (PROJECT_ROOT / "notebooks").exists():
        problems.append("Leftover notebooks/ folder (this project uses .py files only)")
    return problems


def run_git(*args: str) -> subprocess.CompletedProcess[str]:
    """Run a Git command in the project folder and capture its output."""
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True
    )


def check_git() -> list[str]:
    """Check that the project has its own repository and ignores private files."""
    result = run_git("rev-parse", "--show-toplevel")
    if result.returncode != 0:
        return ["The project is not a Git repository"]

    git_root = Path(result.stdout.strip())
    if not git_root.samefile(PROJECT_ROOT):
        return [f"Git root is {git_root}, not the project folder"]

    return [
        f"Not covered by .gitignore: {path}"
        for path in MUST_BE_IGNORED
        if run_git("check-ignore", "--quiet", path).returncode != 0
    ]


CHECKS = {
    "Python environment": check_python,
    "Required packages": check_packages,
    "Dependency consistency": check_dependencies,
    "Project structure": check_structure,
    "Git repository": check_git,
}


def main() -> int:
    """Run every check, log the results and return the exit code."""
    setup_logging()
    failed = 0
    for title, check in CHECKS.items():
        logger.info("Checking: %s", title)
        problems = check()
        for problem in problems:
            logger.error("    %s", problem)
        logger.info("%s: %s", "FAIL" if problems else "PASS", title)
        failed += bool(problems)

    logger.info("%d of %d checks passed", len(CHECKS) - failed, len(CHECKS))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
