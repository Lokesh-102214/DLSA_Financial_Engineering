"""Configuration loading helpers for the DLSA India data pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "data_pipeline.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML pipeline configuration and resolve project-relative directories."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = path.resolve().parent.parent
    resolved_paths = {}
    for key, rel_val in cfg.get("paths", {}).items():
        p = Path(rel_val)
        resolved_paths[key] = str(p if p.is_absolute() else (root / p))
    cfg["paths"] = resolved_paths
    cfg["_project_root"] = str(root)
    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create configured storage directories if they do not exist."""
    for dir_path in cfg.get("paths", {}).values():
        Path(dir_path).mkdir(parents=True, exist_ok=True)
