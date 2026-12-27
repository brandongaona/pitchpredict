"""Phase 1 data pipeline: download -> standardize -> merge -> validate -> save.

Run:  python -m src.data.pipeline [--skip-download] [--force-download]

Outputs:
  data/interim/football_data_standardized.parquet
  data/interim/fpl_standardized.parquet
  data/processed/matches.parquet (+ .csv)          completed matches, with target
  data/processed/fixtures_upcoming.parquet (+ .csv) scheduled matches, no outcomes
  reports/data_quality/*                            quality and coverage reports
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

import pandas as pd

from src.config import project_path, setup_logging
from src.data.download import download_all
from src.data.football_data import load_football_data
from src.data.fpl import load_fpl
from src.data.kaggle import cross_check, load_kaggle
from src.data.merge import merge_sources
from src.data.quality import write_reports
from src.data.validation import find_duplicate_matches

logger = logging.getLogger(__name__)


def _save(df: pd.DataFrame, name: str, *, folder: str, csv: bool = False) -> None:
    out_dir = project_path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"{name}.parquet", index=False)
    if csv:
        df.to_csv(out_dir / f"{name}.csv", index=False)


def run(
    skip_download: bool = False,
    force_download: bool = False,
    check: Callable[[pd.DataFrame, pd.DataFrame], None] | None = None,
) -> dict:
    """Run the full Phase 1 pipeline and return the summary dict.

    ``check(matches, fixtures)`` may raise to reject the new tables. It runs
    before the processed tables are replaced, so the last good ones survive.
    """
    if not skip_download:
        download_all(force=force_download)

    fd = load_football_data()
    fpl = load_fpl()
    _save(fd, "football_data_standardized", folder="interim")
    _save(fpl, "fpl_standardized", folder="interim")

    matches, fixtures, conflicts = merge_sources(fd, fpl)

    duplicates = find_duplicate_matches(matches)
    if not duplicates.empty:
        raise ValueError(f"{len(duplicates)} duplicate match rows:\n{duplicates.head()}")
    if fixtures["match_id"].isin(matches["match_id"]).any():
        raise ValueError("A fixture is listed both as completed and upcoming")

    if check is not None:
        check(matches, fixtures)

    kaggle = load_kaggle()
    kaggle_check = cross_check(matches, kaggle) if kaggle is not None else None

    _save(matches, "matches", folder="processed", csv=True)
    _save(fixtures, "fixtures_upcoming", folder="processed", csv=True)
    summary = write_reports(
        project_path("reports") / "data_quality", matches, fixtures, conflicts, kaggle_check
    )
    logger.info("Saved %d matches and %d fixtures", len(matches), len(fixtures))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 1 data pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="use cached raw files only")
    parser.add_argument("--force-download", action="store_true", help="ignore the download cache")
    args = parser.parse_args()
    setup_logging()
    summary = run(skip_download=args.skip_download, force_download=args.force_download)
    for key, value in summary.items():
        logger.info("%s: %s", key, value)


if __name__ == "__main__":
    main()
