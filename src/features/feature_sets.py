"""Named feature groups for model configurations and ablation experiments.

Every feature column belongs to exactly one group (checked by tests).

* CORE: groups available in every season since 2010-11.
* ENHANCED: CORE + FPL advanced stats (only meaningful from 2024-25).
"""

from __future__ import annotations

import re

# Ordered (group, regex) rules: the first match wins.
_RULES: list[tuple[str, str]] = [
    ("elo", r"^(home_elo|away_elo|elo_diff|elo_home_expected_score)$"),
    ("h2h", r"^h2h_"),
    ("venue", r"^(home|away)_venue_"),
    (
        "standings",
        r"^((home|away)_(season_played|league_position|season_ppg|season_gd_per_game)"
        r"|position_diff|season_ppg_diff)$",
    ),
    (
        "context",
        r"^((home|away)_(days_since_last_match|matches_last_window_days|is_promoted)"
        r"|rest_days_diff|no_crowd)$",
    ),
    (
        "advanced",
        r"^((home|away)_(adv_n|xg_|npxg_|set_piece_xg_|big_chances_|possession_avg"
        r"|pass_accuracy|cross_accuracy|long_ball|accurate_long_balls|tackles_won"
        r"|interceptions|blocks|clearances|aerial_duel|finishing_overperformance"
        r"|goals_conceded_vs_xga)|xg_exp_goals_proxy_(home|away)|possession_diff|xg_diff)",
    ),
    (
        "attack_defence",
        r"^((home|away)_(shots_|sot_|corners_|shot_conversion|shot_accuracy"
        r"|sot_conceded_conversion|clean_sheet_rate)|exp_goals_proxy_(home|away))",
    ),
    (
        "form_goals",
        r"^((home|away)_(n_last|ppg_last|win_rate_last|draw_rate_last|loss_rate_last"
        r"|gf_avg_last|ga_avg_last|gd_avg_last|weighted_ppg|unbeaten_streak)"
        r"|ppg_diff_last|gd_avg_diff_last|weighted_ppg_diff)",
    ),
]

CORE_GROUPS = ["form_goals", "elo", "venue", "h2h", "attack_defence", "standings", "context"]
ENHANCED_GROUPS = [*CORE_GROUPS, "advanced"]

# Never allowed as model inputs (outcomes, identifiers, market odds, source Elo).
FORBIDDEN_PATTERNS = [
    r"^target$",
    r"^result",
    r"goals$",
    r"^ht_",
    r"^odds_",
    r"^fpl_",
    r"^referee$",
    r"^(home|away)_(shots|shots_on_target|corners|fouls|yellow_cards|red_cards|xg|possession)$",
]


def group_of(column: str) -> str | None:
    """Return the feature group a column belongs to, or None."""
    for group, pattern in _RULES:
        if re.search(pattern, column):
            return group
    return None


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Map every group name to its columns (in input order)."""
    groups: dict[str, list[str]] = {group: [] for group, _ in _RULES}
    for column in columns:
        group = group_of(column)
        if group is None:
            raise ValueError(f"Feature column {column!r} matches no feature group")
        groups[group].append(column)
    return groups


def select_features(columns: list[str], groups: list[str]) -> list[str]:
    """Columns belonging to any of ``groups``."""
    return [c for c in columns if group_of(c) in set(groups)]


def assert_no_forbidden(columns: list[str]) -> None:
    """Raise if an outcome, odds or identifier column is used as a feature."""
    bad = [c for c in columns if any(re.search(p, c) for p in FORBIDDEN_PATTERNS)]
    if bad:
        raise ValueError(f"Forbidden columns in feature set: {bad}")
