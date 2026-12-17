# Data dictionary

Standardized tables produced by `python -m src.data.pipeline`.

- `data/processed/matches.parquet` (and `.csv`): one row per **completed** Premier League match. This is the only table with outcomes and the only source of training labels.
- `data/processed/fixtures_upcoming.parquet` (and `.csv`): one row per **scheduled** match. It has no outcome or match-statistic columns by design.

Conventions:
- `home_*` / `away_*` columns describe the home and away team of that match.
- Missing values are **NA, never 0**. A statistic that a source does not provide for a season stays NA. Missing-value rates by season are in `reports/data_quality/missing_pct_by_season.csv`.
- Every column after `result_source` describes **what happened in the match**. None of them is a valid pre-match feature for its own row. In Phase 2 they may only be used as rolling inputs taken from *earlier* matches.

## Identity and timing

| column | type | description |
|---|---|---|
| `match_id` | string | `<season>_<home-slug>_<away-slug>`, e.g. `2025-2026_arsenal_chelsea`. Unique because each home/away pairing is played once per season. |
| `season` | string | `YYYY-YYYY`, e.g. `2025-2026`. |
| `season_start_year` | int | First year of the season. |
| `gameweek` | Int64 | FPL gameweek (2024-25 onward only, otherwise NA). Use it to describe matches, **not** to order them: rescheduled games are played outside their gameweek. |
| `match_date` | date | Match date in UK local time (Football-Data `Date`). |
| `kickoff_utc` | datetime (UTC) | Kickoff time. Comes from Football-Data `Time` (UK local, converted to UTC) from 2019-20 onward; NA before that. For fixtures it comes from FPL. |
| `kickoff_time_known` | bool | Whether `kickoff_utc` is present. When it is false, chronological processing must treat all matches on the same date as simultaneous. |
| `home_team`, `away_team` | string | Canonical team name (Football-Data spelling, see `src/data/teams.py`). |
| `status` | string | `completed` (matches table) or `scheduled` (fixtures table). |

## Outcome (target)

| column | type | description |
|---|---|---|
| `home_goals`, `away_goals` | Int64 | Full-time goals. |
| `result` | string | `H` home win, `D` draw, `A` away win. Checked against the goals. |
| `target` | Int64 | Model label: **0 = away win, 1 = draw, 2 = home win**. |
| `result_source` | string | Source of the result: `football_data`, or `fpl_core_insights` when Football-Data has not published the match yet. |

## Match statistics (Football-Data.co.uk, every season)

| column | description |
|---|---|
| `ht_home_goals`, `ht_away_goals`, `ht_result` | Half-time score and result. |
| `referee` | Referee name. |
| `home_shots`, `away_shots` | Total shots. |
| `home_shots_on_target`, `away_shots_on_target` | Shots on target. |
| `home_fouls`, `away_fouls` | Fouls committed. |
| `home_corners`, `away_corners` | Corners won. |
| `home_yellow_cards`, `away_yellow_cards`, `home_red_cards`, `away_red_cards` | Cards. |

## Betting odds (Football-Data.co.uk)

Decimal odds published **before** kickoff. **Decision (2026-12-17): benchmark only.** The core model never uses them as inputs; they are used to compare our probabilities with the betting market. A later, separately labelled experiment may add them as features (`features.use_market_odds` in `config.yaml`, default `false`).

| column | description |
|---|---|
| `odds_b365_home/draw/away` | Bet365 pre-match odds. Available in every season. |
| `odds_avg_home/draw/away` | Market-average pre-match odds. |
| `odds_avg_source` | `BbAv`: BetBrain average, up to 2018-19. `Avg`: Football-Data's own average, 2019-20 onward. The bookmaker panels differ, so the series is not perfectly consistent across that boundary. |

## FPL Core Insights (2024-25 onward only; NA before)

| column | description |
|---|---|
| `has_fpl_stats` | True when both `home_xg` and `away_xg` are present. |
| `fpl_match_id` | FPL Core Insights match identifier. |
| `fpl_home_elo`, `fpl_away_elo` | Elo ratings published by the source. **Not a safe feature**: it is undocumented whether they are pre- or post-match, and they are mostly missing in 2026-27. Kept for comparison with our own Elo in Phase 2. |
| `*_possession` | Possession %, 0-100. |
| `*_xg`, `*_npxg` | Expected goals; non-penalty expected goals. |
| `*_xg_open_play`, `*_xg_set_play` | xG split into open play and set pieces. |
| `*_xgot` | Expected goals on target (post-shot xG). |
| `*_big_chances`, `*_big_chances_missed` | Big chances created / missed. |
| `*_shots_inside_box`, `*_shots_outside_box`, `*_blocked_shots`, `*_hit_woodwork` | Shot breakdown. These use FotMob/Opta definitions, so totals may not equal Football-Data `*_shots`. |
| `*_touches_in_opposition_box` | Touches in the opponent's penalty area. |
| `*_passes`, `*_accurate_passes`, `*_pass_accuracy_pct` | Passing volume and accuracy. |
| `*_accurate_long_balls`, `*_long_ball_accuracy_pct` | Long balls. |
| `*_accurate_crosses`, `*_cross_accuracy_pct` | Crosses. |
| `*_offsides` | Offsides. |
| `*_tackles_won`, `*_tackles_won_pct` | Tackles won (`_pct` is missing in 2026-27). |
| `*_interceptions`, `*_blocks`, `*_clearances` | Defensive actions. |
| `*_keeper_saves` | Goalkeeper saves. |
| `*_duels_won`, `*_aerial_duels_won`, `*_aerial_duel_success_pct` | Duels. |

FPL stats are set to NA for matches where FPL's score disagrees with Football-Data. The source probably captured those matches before full time. See `reports/data_quality/source_conflicts.csv`.

## Fixtures table

`match_id`, `season`, `season_start_year`, `gameweek`, `match_date`, `kickoff_utc`, `kickoff_time_known`, `home_team`, `away_team`, `status` (`scheduled`) and `fpl_match_id`, defined as above. A fixture whose kickoff is in the past but has no result is probably postponed. Phase 5 will handle that.
