"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    if config_path is None:
        cfg_file = PROJECT_ROOT / "configs" / "default.yaml"
    else:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = (PROJECT_ROOT / cfg_file).resolve()

    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["_project_root"] = str(PROJECT_ROOT)
    cfg["_config_path"] = str(cfg_file)
    return cfg


def resolve_path(cfg: dict[str, Any], path_value: str | Path) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (Path(cfg.get("_project_root", PROJECT_ROOT)) / p).resolve()
