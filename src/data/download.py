"""Download raw data files and cache them unchanged on disk.

Raw files are stored byte-for-byte as served, so the raw layer is always a
faithful copy of the source. Every download is recorded in a JSON manifest
(URL, UTC timestamp, SHA-256, size) for provenance.

Caching rule:
* Completed seasons are downloaded once and then reused, but a copy fetched
  while the season was still being played is refreshed once it has ended.
* The current season (the last configured one) is refreshed when the cached
  copy is older than ``download.current_season_max_age_hours``.
* ``force=True`` re-downloads everything.

Run:  python -m src.data.download [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import requests

from src.config import (
    PROJECT_ROOT,
    load_config,
    project_path,
    season_label,
    season_start_years,
    setup_logging,
)

logger = logging.getLogger(__name__)


@dataclass
class DownloadResult:
    """Outcome of one file download attempt."""

    path: Path
    url: str
    status: str  # "downloaded", "cached", "not_found", "failed"
    detail: str = ""


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #
def _load_manifest() -> dict[str, dict]:
    path = project_path("manifest")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_manifest(manifest: dict[str, dict]) -> None:
    path = project_path("manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _manifest_key(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _is_fresh(
    path: Path,
    manifest: dict[str, dict],
    max_age: timedelta | None,
    complete_after: datetime | None = None,
) -> bool:
    """A cached file is fresh if it exists and is recent enough: younger than
    ``max_age``, and downloaded after ``complete_after``, when those are set."""
    if not path.exists():
        return False
    if max_age is None and complete_after is None:
        return True
    entry = manifest.get(_manifest_key(path))
    if entry is None:
        return False
    downloaded_at = datetime.fromisoformat(entry["downloaded_at"])
    if complete_after is not None and downloaded_at < complete_after:
        return False
    return max_age is None or datetime.now(UTC) - downloaded_at < max_age


def fetch_to_file(
    url: str,
    path: Path,
    manifest: dict[str, dict],
    *,
    max_age: timedelta | None = None,
    complete_after: datetime | None = None,
    force: bool = False,
) -> DownloadResult:
    """Download ``url`` to ``path`` unless a fresh cached copy exists."""
    if not force and _is_fresh(path, manifest, max_age, complete_after):
        return DownloadResult(path, url, "cached")

    timeout = load_config()["download"]["timeout_seconds"]
    try:
        response = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        return DownloadResult(path, url, "failed", str(exc))

    if response.status_code == 404:
        return DownloadResult(path, url, "not_found")
    if not response.ok:
        return DownloadResult(path, url, "failed", f"HTTP {response.status_code}")

    content = response.content
    # An error page served with status 200 must not replace a good file.
    if not content.strip() or content.lstrip()[:1] == b"<":
        return DownloadResult(path, url, "failed", "empty or HTML response")

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(content)
    partial.replace(path)  # atomic: an interrupted run can't leave half a file
    manifest[_manifest_key(path)] = {
        "url": url,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    return DownloadResult(path, url, "downloaded")


def _max_age_for(start_year: int) -> timedelta | None:
    """Only the most recent configured season is treated as in progress."""
    if start_year == season_start_years()[-1]:
        hours = load_config()["download"]["current_season_max_age_hours"]
        return timedelta(hours=hours)
    return None


def _complete_after(start_year: int) -> datetime | None:
    """When a past season's file is final. 1 August also covers the COVID
    season, which ended on 26 July 2020."""
    if start_year == season_start_years()[-1]:
        return None
    return datetime(start_year + 1, 8, 1, tzinfo=UTC)


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def football_data_url(start_year: int) -> str:
    """URL of one Football-Data season, e.g. 2025 -> .../mmz4281/2526/E0.csv."""
    cfg = load_config()["football_data"]
    code = f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"
    return f"{cfg['base_url']}/{code}/{cfg['league_code']}.csv"


def football_data_path(start_year: int) -> Path:
    """Local raw path of one Football-Data season."""
    return project_path("raw_football_data") / f"EPL_{start_year}_{start_year + 1}.csv"


def download_football_data(force: bool = False) -> list[DownloadResult]:
    """Download every configured Football-Data.co.uk season."""
    manifest = _load_manifest()
    results = []
    for year in season_start_years():
        result = fetch_to_file(
            football_data_url(year),
            football_data_path(year),
            manifest,
            max_age=_max_age_for(year),
            complete_after=_complete_after(year),
            force=force,
        )
        results.append(result)
        logger.info("football-data %s: %s %s", season_label(year), result.status, result.detail)
    _save_manifest(manifest)
    return results


def fpl_raw_path(season: str, relative: str) -> Path:
    """Local mirror path of one FPL Core Insights file."""
    return project_path("raw_fpl") / season / relative


def _fpl_url(season: str, relative: str) -> str:
    base = load_config()["fpl_core_insights"]["raw_base_url"]
    return f"{base}/{season}/{quote(relative)}"


def fpl_match_files(season: str) -> list[str]:
    """Relative paths of the match files for one FPL season."""
    cfg = load_config()["fpl_core_insights"]
    season_cfg = cfg["seasons"][season]
    if season_cfg["layout"] == "single_file":
        return [season_cfg["matches"]]
    return [season_cfg["matches"].format(gw=gw) for gw in range(1, cfg["gameweeks"] + 1)]


def download_fpl(force: bool = False) -> list[DownloadResult]:
    """Download FPL Core Insights Premier League match and team files."""
    cfg = load_config()["fpl_core_insights"]
    manifest = _load_manifest()
    results = []
    for season, season_cfg in cfg["seasons"].items():
        max_age = _max_age_for(int(season[:4]))
        relatives = [season_cfg["teams"], *fpl_match_files(season)]
        season_results = [
            fetch_to_file(
                _fpl_url(season, rel),
                fpl_raw_path(season, rel),
                manifest,
                max_age=max_age,
                complete_after=_complete_after(int(season[:4])),
                force=force,
            )
            for rel in relatives
        ]
        results.extend(season_results)
        counts: dict[str, int] = {}
        for r in season_results:
            counts[r.status] = counts.get(r.status, 0) + 1
        logger.info("fpl %s: %s", season, counts)
        for r in season_results:
            if r.status == "failed":
                logger.warning("fpl %s failed: %s (%s)", season, r.url, r.detail)
    _save_manifest(manifest)
    return results


def kaggle_path() -> Path:
    """Local raw path of the Kaggle archive."""
    return project_path("raw_kaggle") / "epl_match_data_2000_2025.zip"


def download_kaggle(force: bool = False) -> DownloadResult | None:
    """Download the optional Kaggle archive (cross-check source only)."""
    cfg = load_config()["kaggle"]
    if not cfg["enabled"]:
        return None
    manifest = _load_manifest()
    result = fetch_to_file(cfg["download_url"], kaggle_path(), manifest, force=force)
    _save_manifest(manifest)
    if result.status in {"failed", "not_found"}:
        logger.warning(
            "Kaggle download unavailable (%s %s). Download it manually; see "
            "docs/data_sources.md. Continuing without it.",
            result.status,
            result.detail,
        )
    else:
        logger.info("kaggle: %s", result.status)
    return result


def download_all(force: bool = False) -> dict[str, list[DownloadResult]]:
    """Download every source. Failures are logged, not raised."""
    kaggle = download_kaggle(force)
    return {
        "football_data": download_football_data(force),
        "fpl_core_insights": download_fpl(force),
        "kaggle": [kaggle] if kaggle else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="ignore the cache")
    args = parser.parse_args()
    setup_logging()
    download_all(force=args.force)


if __name__ == "__main__":
    main()
