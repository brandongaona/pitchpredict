"""Data-quality and coverage reporting for the standardized dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.fpl import advanced_stat_columns
from src.data.merge import TARGET_LABELS
from src.data.validation import find_duplicate_matches, season_team_counts

# Column groups used for the coverage-by-season table.
COVERAGE_GROUPS: dict[str, list[str]] = {
    "kickoff_time": ["kickoff_utc"],
    "half_time_score": ["ht_home_goals", "ht_away_goals"],
    "referee": ["referee"],
    "shots": ["home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target"],
    "fouls_corners_cards": [
        "home_fouls",
        "away_fouls",
        "home_corners",
        "away_corners",
        "home_yellow_cards",
        "away_yellow_cards",
        "home_red_cards",
        "away_red_cards",
    ],
    "odds_b365": ["odds_b365_home", "odds_b365_draw", "odds_b365_away"],
    "odds_market_avg": ["odds_avg_home", "odds_avg_draw", "odds_avg_away"],
    "fpl_xg_possession": ["home_xg", "away_xg", "home_possession", "away_possession"],
    "fpl_all_advanced": advanced_stat_columns(),
    "fpl_elo": ["fpl_home_elo", "fpl_away_elo"],
}


def missing_by_season(matches: pd.DataFrame) -> pd.DataFrame:
    """Percent of missing values per column (rows) and season (columns)."""
    return (matches.isna().groupby(matches["season"]).mean().T * 100).round(1)


def coverage_by_season(matches: pd.DataFrame) -> pd.DataFrame:
    """Percent of matches per season with every column of a group present."""
    table = {
        group: matches[cols].notna().all(axis=1).groupby(matches["season"]).mean() * 100
        for group, cols in COVERAGE_GROUPS.items()
    }
    return pd.DataFrame(table).round(1)


def outcome_distribution(matches: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares of away win / draw / home win."""
    counts = matches["target"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "label": [TARGET_LABELS[int(t)] for t in counts.index],
            "count": counts.values,
            "share": (counts / counts.sum()).round(4).values,
        },
        index=counts.index.rename("target"),
    )


def build_summary(
    matches: pd.DataFrame,
    fixtures: pd.DataFrame,
    conflicts: pd.DataFrame,
    kaggle_check: pd.DataFrame | None,
) -> dict:
    """Headline numbers for the data-quality report."""
    duplicates = find_duplicate_matches(matches)
    summary = {
        "completed_matches": int(len(matches)),
        "unique_match_ids": int(matches["match_id"].nunique()),
        "seasons": sorted(matches["season"].unique().tolist()),
        "first_match_date": str(matches["match_date"].min().date()),
        "last_match_date": str(matches["match_date"].max().date()),
        "teams": int(pd.concat([matches["home_team"], matches["away_team"]]).nunique()),
        "duplicate_rows": int(len(duplicates)),
        "results_by_source": matches["result_source"].value_counts().to_dict(),
        "matches_with_fpl_stats": int(matches["has_fpl_stats"].sum()),
        "upcoming_fixtures": int(len(fixtures)),
        "next_fixture_utc": str(fixtures["kickoff_utc"].min()) if len(fixtures) else None,
        "source_conflicts": conflicts["conflict"].value_counts().to_dict(),
        "outcome_distribution": {
            row.label: {"count": int(row.count), "share": float(row.share)}
            for row in outcome_distribution(matches).itertuples()
        },
    }
    if kaggle_check is not None:
        summary["kaggle_cross_check"] = {
            "matches_compared": int(len(kaggle_check)),
            "score_disagreements": int((~kaggle_check["score_agrees"]).sum()),
            "date_disagreements": int((~kaggle_check["date_agrees"]).sum()),
        }
    return summary


def write_reports(
    out_dir: Path,
    matches: pd.DataFrame,
    fixtures: pd.DataFrame,
    conflicts: pd.DataFrame,
    kaggle_check: pd.DataFrame | None,
) -> dict:
    """Write every report table plus summary.json and summary.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    missing_by_season(matches).to_csv(out_dir / "missing_pct_by_season.csv")
    coverage_by_season(matches).to_csv(out_dir / "coverage_by_season.csv")
    season_team_counts(matches).to_csv(out_dir / "season_team_counts.csv", index=False)
    outcome_distribution(matches).to_csv(out_dir / "outcome_distribution.csv")
    conflicts.to_csv(out_dir / "source_conflicts.csv", index=False)
    find_duplicate_matches(matches).to_csv(out_dir / "duplicates.csv", index=False)
    if kaggle_check is not None:
        mismatches = kaggle_check[~(kaggle_check["score_agrees"] & kaggle_check["date_agrees"])]
        mismatches.to_csv(out_dir / "kaggle_cross_check_mismatches.csv", index=False)

    summary = build_summary(matches, fixtures, conflicts, kaggle_check)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(_summary_markdown(summary, matches), encoding="utf-8")
    return summary


def _summary_markdown(summary: dict, matches: pd.DataFrame) -> str:
    lines = [
        "# Data quality summary",
        "",
        "Generated by `python -m src.data.pipeline`. Do not edit by hand.",
        "",
        f"- Completed matches: **{summary['completed_matches']}** "
        f"({summary['unique_match_ids']} unique ids, {summary['duplicate_rows']} duplicate rows)",
        f"- Seasons: {summary['seasons'][0]} to {summary['seasons'][-1]} "
        f"({len(summary['seasons'])} seasons)",
        f"- Date range: {summary['first_match_date']} to {summary['last_match_date']}",
        f"- Distinct teams: {summary['teams']}",
        f"- Results by source: {summary['results_by_source']}",
        f"- Matches with FPL advanced stats: {summary['matches_with_fpl_stats']}",
        f"- Upcoming fixtures: {summary['upcoming_fixtures']} "
        f"(next kickoff {summary['next_fixture_utc']})",
        f"- Source conflicts: {summary['source_conflicts']}",
    ]
    if "kaggle_cross_check" in summary:
        lines.append(f"- Kaggle cross-check: {summary['kaggle_cross_check']}")
    lines += ["", "## Outcome distribution", "", "| outcome | count | share |", "|---|---|---|"]
    for label, row in summary["outcome_distribution"].items():
        lines.append(f"| {label} | {row['count']} | {row['share']:.1%} |")
    lines += ["", "## Coverage by season (% of matches with the group complete)", ""]
    lines.append(_markdown_table(coverage_by_season(matches)))
    return "\n".join(lines) + "\n"


def _markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table without extra dependencies."""
    header = [df.index.name or "", *map(str, df.columns)]
    rows = [[str(idx), *map(str, row)] for idx, row in zip(df.index, df.to_numpy())]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)
