"""YAML configuration and project-root path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upward for pyproject.toml."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate

    return Path.cwd().resolve()


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a relative path against the project root without hard-coding paths."""
    target = Path(path)
    if target.is_absolute():
        return target
    base = root if root is not None else get_project_root()
    return (base / target).resolve()


def load_config(config_path: str | Path, root: Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and return it as a dictionary."""
    resolved = resolve_path(config_path, root=root)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}")
    return data
