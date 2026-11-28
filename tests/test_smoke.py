"""Smoke tests verifying package setup, YAML config loading, and seeding."""

from __future__ import annotations

import random

import climatescope
from climatescope.utils import get_logger, get_project_root, load_config, resolve_path, set_seed


def test_package_version() -> None:
    assert climatescope.__version__ == "0.1.0"


def test_project_root_contains_pyproject() -> None:
    root = get_project_root()
    assert (root / "pyproject.toml").is_file()


def test_load_data_config() -> None:
    cfg = load_config("configs/data.yaml")
    assert cfg["seed"] == 42
    assert cfg["splits"]["train_companies"] == 7
    assert cfg["splits"]["val_companies"] == 2
    assert cfg["splits"]["test_companies"] == 2
    raw_dir = resolve_path(cfg["paths"]["raw_pdfs_dir"])
    assert raw_dir.name == "raw"


def test_set_seed_is_reproducible() -> None:
    set_seed(42)
    first = [random.random() for _ in range(5)]
    set_seed(42)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_logger_creation() -> None:
    logger = get_logger("climatescope.test")
    assert logger.name == "climatescope.test"
    assert len(logger.handlers) == 1
