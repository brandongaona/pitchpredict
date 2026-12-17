"""Project configuration and shared helpers (paths, logging)."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load ``config.yaml`` once and cache it."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def project_path(key: str) -> Path:
    """Resolve a path from the ``paths`` section of the config."""
    return PROJECT_ROOT / load_config()["paths"][key]


def season_label(start_year: int) -> str:
    """Return the canonical season label, e.g. ``2010 -> '2010-2011'``."""
    return f"{start_year}-{start_year + 1}"


def season_start_years() -> list[int]:
    """All configured season start years, oldest first."""
    seasons = load_config()["seasons"]
    return list(range(seasons["first_start_year"], seasons["last_start_year"] + 1))


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a simple, consistent log format for scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
