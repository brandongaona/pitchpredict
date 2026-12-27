"""Build point-in-time features for completed matches and upcoming fixtures.

``build_features`` is the single entry point used for BOTH training data and
live predictions, so the two can never diverge.

Run:  python -m src.features.build
Outputs:
  data/processed/features_matches.parquet   completed matches + target
  data/processed/features_fixtures.parquet  scheduled matches (no target)
  data/processed/feature_schema.json        groups, parameters, timestamps
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime

import pandas as pd

from src.config import load_config, project_path, setup_logging
from src.data.validation import find_duplicate_matches
from src.features.elo import EloProcessor
from src.features.feature_sets import (
    CORE_GROUPS,
    ENHANCED_GROUPS,
    assert_no_forbidden,
    feature_groups,
)
from src.features.league import HeadToHeadProcessor, SeasonContextProcessor, StandingsProcessor
from src.features.team_form import TeamFormProcessor
from src.features.timeline import run_timeline

logger = logging.getLogger(__name__)

# The only columns of a target row the engine may look at. Outcome columns
# are dropped before the timeline runs, so a target's own result can't leak.
TARGET_META = ["match_id", "season", "match_date", "kickoff_utc", "home_team", "away_team"]
OPTIONAL_META = ["prediction_cutoff_utc"]
OUTPUT_META = [
    "match_id",
    "season",
    "season_start_year",
    "match_date",
    "kickoff_utc",
    "cutoff_utc",
    "home_team",
    "away_team",
    "status",
]


def _processors(params: dict | None) -> list:
    params = params or {}
    return [
        EloProcessor(params.get("elo")),
        TeamFormProcessor(params),
        StandingsProcessor(),
        HeadToHeadProcessor(params),
        SeasonContextProcessor(),
    ]


def _add_matchup_features(df: pd.DataFrame) -> pd.DataFrame:
    """Differences and attack-vs-defence combinations of the two teams."""
    out = df.copy()
    out["ppg_diff_last5"] = out["home_ppg_last5"] - out["away_ppg_last5"]
    out["gd_avg_diff_last10"] = out["home_gd_avg_last10"] - out["away_gd_avg_last10"]
    out["weighted_ppg_diff"] = out["home_weighted_ppg"] - out["away_weighted_ppg"]
    # Attack strength vs the opponent's defensive weakness: average of what
    # the attacker usually scores and what the defender usually concedes.
    out["exp_goals_proxy_home"] = (out["home_gf_avg_last10"] + out["away_ga_avg_last10"]) / 2
    out["exp_goals_proxy_away"] = (out["away_gf_avg_last10"] + out["home_ga_avg_last10"]) / 2
    out["xg_exp_goals_proxy_home"] = (out["home_xg_for_avg"] + out["away_xg_against_avg"]) / 2
    out["xg_exp_goals_proxy_away"] = (out["away_xg_for_avg"] + out["home_xg_against_avg"]) / 2
    out["xg_diff"] = (out["home_xg_for_avg"] - out["home_xg_against_avg"]) - (
        out["away_xg_for_avg"] - out["away_xg_against_avg"]
    )
    out["possession_diff"] = out["home_possession_avg"] - out["away_possession_avg"]
    # Positive = home team higher in the table (smaller position number).
    out["position_diff"] = out["away_league_position"] - out["home_league_position"]
    out["season_ppg_diff"] = out["home_season_ppg"] - out["away_season_ppg"]
    out["rest_days_diff"] = out["home_days_since_last_match"] - out["away_days_since_last_match"]
    return out


def build_features(
    matches: pd.DataFrame,
    fixtures: pd.DataFrame | None = None,
    params: dict | None = None,
) -> pd.DataFrame:
    """Compute pre-match features for every completed match and fixture.

    Args:
        matches: completed matches (history and training targets). Must
            include goals for every row.
        fixtures: optional scheduled matches; no outcome columns needed.
            May carry ``prediction_cutoff_utc`` to predict earlier than kickoff.
        params: optional overrides of ``config.yaml`` feature settings,
            e.g. ``{"elo": {"k_factor": 30}}``.

    Returns:
        One row per input match: metadata, ``target`` (NA for fixtures)
        and feature columns.
    """
    if matches[["home_goals", "away_goals"]].isna().any().any():
        raise ValueError("matches must be completed (goals present)")
    fixtures = fixtures if fixtures is not None else pd.DataFrame(columns=TARGET_META)

    meta_cols = TARGET_META + [c for c in OPTIONAL_META if c in fixtures]
    targets = pd.concat(
        [
            matches[TARGET_META].assign(status="completed"),
            fixtures[[c for c in meta_cols if c in fixtures]].assign(status="scheduled"),
        ],
        ignore_index=True,
    )
    duplicates = find_duplicate_matches(targets)
    if not duplicates.empty:
        raise ValueError(f"Duplicate matches in input:\n{duplicates[TARGET_META]}")

    features = run_timeline(targets.drop(columns=["status"]), matches, _processors(params))
    features = _add_matchup_features(features)

    out = pd.concat([targets[["status"]], features], axis=1)
    out = pd.concat([targets[TARGET_META], out], axis=1)
    out["season_start_year"] = out["season"].str[:4].astype(int)
    target_map = matches.set_index("match_id")["target"] if "target" in matches else None
    out["target"] = (
        out["match_id"].map(target_map).astype("Int64") if target_map is not None else pd.NA
    )

    feature_cols = feature_columns(out)
    assert_no_forbidden(feature_cols)
    feature_groups(feature_cols)  # raises if a column has no group
    return out[OUTPUT_META + ["target"] + feature_cols]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All feature columns of a ``build_features`` output."""
    excluded = set(OUTPUT_META) | {"target"} | set(TARGET_META) | set(OPTIONAL_META)
    return [c for c in df.columns if c not in excluded]


class StaleFeaturesError(RuntimeError):
    """The feature tables were not built from the current match tables."""


def source_fingerprint(matches: pd.DataFrame, fixtures: pd.DataFrame) -> str:
    """Content hash of the match tables that a feature build was made from."""
    digest = hashlib.sha256()
    for table in (matches, fixtures):
        digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def assert_features_current() -> None:
    """Raise if the pipeline has changed the match tables since the last build.

    Without this check, running the pipeline without rebuilding features (or
    running both at once) silently predicts and evaluates on old results.
    """
    processed = project_path("processed")
    schema = json.loads((processed / "feature_schema.json").read_text(encoding="utf-8"))
    current = source_fingerprint(
        pd.read_parquet(processed / "matches.parquet"),
        pd.read_parquet(processed / "fixtures_upcoming.parquet"),
    )
    if schema.get("source_fingerprint") != current:
        raise StaleFeaturesError(
            "Features are out of date with the match data: run `python -m src.features.build`"
        )


def build_and_save() -> None:
    """Rebuild every feature table from the current match tables."""
    processed = project_path("processed")
    matches = pd.read_parquet(processed / "matches.parquet")
    fixtures = pd.read_parquet(processed / "fixtures_upcoming.parquet")
    features = build_features(matches, fixtures)

    done = features[features["status"] == "completed"]
    upcoming = features[features["status"] == "scheduled"]
    done.to_parquet(processed / "features_matches.parquet", index=False)
    upcoming.to_parquet(processed / "features_fixtures.parquet", index=False)

    cols = feature_columns(features)
    groups = feature_groups(cols)
    schema = {
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_fingerprint": source_fingerprint(matches, fixtures),
        "data_last_match_date": str(matches["match_date"].max().date()),
        "n_completed": int(len(done)),
        "n_fixtures": int(len(upcoming)),
        "n_features": len(cols),
        "groups": groups,
        "core_groups": CORE_GROUPS,
        "enhanced_groups": ENHANCED_GROUPS,
        "feature_params": load_config()["features"],
    }
    (processed / "feature_schema.json").write_text(
        json.dumps(schema, indent=2, default=str), encoding="utf-8"
    )
    logger.info(
        "Built %d features for %d matches and %d fixtures", len(cols), len(done), len(upcoming)
    )
    for group, members in groups.items():
        logger.info("  %-15s %3d features", group, len(members))
    logger.info("Elo check: final top 5 %s", _top_elo(features))


def _top_elo(features: pd.DataFrame) -> list[tuple[str, float]]:
    last = features[features["status"] == "scheduled"].head(10)
    if last.empty:
        return []
    ratings = pd.concat(
        [last.set_index("home_team")["home_elo"], last.set_index("away_team")["away_elo"]]
    )
    return [
        (t, round(float(r), 1)) for t, r in ratings.sort_values(ascending=False).head(5).items()
    ]


def main() -> None:
    setup_logging()
    build_and_save()


if __name__ == "__main__":
    main()
