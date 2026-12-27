"""Scheduled refresh: new results in, new pre-match forecasts out.

    python -m src.predict.refresh [--skip-download]

Steps: download -> check sources -> merge -> check tables -> rebuild features
-> predict with the frozen models -> write new records.

It fails safely. Any problem stops the run with exit code 1 before a forecast
is written, and the last good match tables stay in place. The outcome of every
run goes to ``reports/predictions/last_refresh.json`` for the dashboard.

It never fits a model and never scores a played match. Missing model files are
an error here; restoring them is a separate, deliberate command.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta

import pandas as pd

from src.config import load_config, project_path, setup_logging
from src.data import pipeline
from src.data.download import DownloadResult, download_all
from src.features.build import assert_features_current, build_and_save
from src.predict import records
from src.predict.engine import load_production_model
from src.predict.predict import next_match_per_team

logger = logging.getLogger(__name__)

SEASON_MATCHES, SEASON_TEAMS = 380, 20


class RefreshError(RuntimeError):
    """The data can't be trusted, so no forecast is made."""


def check_downloads(results: dict[str, list[DownloadResult]]) -> None:
    """Every required file must be there. Kaggle is an optional cross-check."""
    missing = [
        f"{r.path.name} ({r.status} {r.detail})".replace(" )", ")")
        for source in ("football_data", "fpl_core_insights")
        for r in results[source]
        if r.status not in {"downloaded", "cached"}
    ]
    if missing:
        raise RefreshError(f"{len(missing)} source files unavailable, e.g. {missing[0]}")


def check_source_age(now: pd.Timestamp) -> None:
    limit = load_config()["production"]["refresh"]["max_source_age_hours"]
    meta = records.source_metadata()
    for source in ("football_data", "fpl"):
        age = now - pd.Timestamp(meta[f"{source}_downloaded_at_utc"])
        if age > timedelta(hours=limit):
            raise RefreshError(f"{source} files are {age.total_seconds() / 3600:.0f} h old")


def overdue_fixtures(fixtures: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Fixtures well past kickoff without a result: postponed, or a stalled source."""
    hours = load_config()["production"]["refresh"]["overdue_after_hours"]
    return fixtures[fixtures["kickoff_utc"] < now - timedelta(hours=hours)]


def check_tables(matches: pd.DataFrame, fixtures: pd.DataFrame, now: pd.Timestamp) -> None:
    """Reject incomplete, shrunken or stalled data before anything is replaced."""
    both = pd.concat([matches, fixtures])
    for season, group in both.groupby("season"):
        teams = group["home_team"].nunique()
        if len(group) != SEASON_MATCHES or teams != SEASON_TEAMS:
            raise RefreshError(
                f"{season} has {len(group)} matches and {teams} teams, "
                f"expected {SEASON_MATCHES} and {SEASON_TEAMS}"
            )
    future = matches[matches["kickoff_utc"] > now]
    if len(future):
        raise RefreshError(f"{len(future)} results are dated in the future")

    previous = project_path("processed") / "matches.parquet"
    if previous.exists():
        lost = set(pd.read_parquet(previous, columns=["match_id"])["match_id"]) - set(
            matches["match_id"]
        )
        if lost:
            raise RefreshError(f"{len(lost)} known results have disappeared, e.g. {min(lost)}")

    overdue = overdue_fixtures(fixtures, now)
    limit = load_config()["production"]["refresh"]["max_overdue_fixtures"]
    if len(overdue) > limit:
        raise RefreshError(f"{len(overdue)} past fixtures have no result: a source has stalled")


def refresh(skip_download: bool = False, now: datetime | None = None) -> dict:
    """Run every step and return a summary. Raises before writing if anything is wrong."""
    cfg = load_config()["production"]
    if not skip_download:
        check_downloads(download_all())
    now = pd.Timestamp(now or datetime.now(UTC))
    check_source_age(now)
    # Checked first: with a missing or altered model, don't touch the data either.
    artifacts = [load_production_model(name) for name in cfg["refresh"]["models"]]

    pipeline.run(skip_download=True, check=lambda m, f: check_tables(m, f, now))
    build_and_save()
    assert_features_current()

    fixtures = pd.read_parquet(project_path("processed") / "features_fixtures.parquet")
    window = next_match_per_team(fixtures, now, cfg["max_days_ahead"])
    new = 0
    if len(window):
        forecasts = pd.concat(
            [records.build_records(a, window, now) for a in artifacts], ignore_index=True
        )
        new = len(records.save_records(forecasts, now))
    return {
        "fixtures_predicted": len(window),
        "new_forecasts": new,
        "overdue_fixtures": sorted(overdue_fixtures(fixtures, now)["match_id"]),
        "unscheduled_fixtures": sorted(fixtures[fixtures["kickoff_utc"].isna()]["match_id"]),
        **records.source_metadata(),
        **records.feature_metadata(),
    }


def write_status(status: dict) -> None:
    path = records.PREDICTIONS_DIR / "last_refresh.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh data and record new forecasts.")
    parser.add_argument("--skip-download", action="store_true", help="use cached raw files only")
    args = parser.parse_args()
    setup_logging()
    started = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        summary = {"status": "ok", **refresh(skip_download=args.skip_download)}
    except Exception as exc:  # any failure must be reported, never half-completed silently
        logger.exception("Refresh stopped: no forecast was written")
        write_status({"status": "failed", "started_at_utc": started, "error": str(exc)})
        return 1
    write_status({"started_at_utc": started, **summary})
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
