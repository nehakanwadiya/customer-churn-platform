"""Load project settings from configs/config.yaml."""

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

REQUIRED_SECTIONS = ("random_seed", "logging", "paths", "datasets")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Read the YAML config and check that the required sections exist."""
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain key-value settings: {path}")

    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Missing config sections in {path}: {missing}")

    return config


def is_online() -> bool:
    """Tell whether this runs on a public server. The online images set the variable."""
    return os.environ.get("CICPP_ONLINE") == "1"


def resolve_path(path: str) -> Path:
    """Turn a config path into an absolute one, based on the project root."""
    # Joining with an absolute path returns that absolute path unchanged.
    return PROJECT_ROOT / path
