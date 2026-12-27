# Feature engineering (Phase 2)

`python -m src.features.build` turns `data/processed/matches.parquet` and `fixtures_upcoming.parquet` into:

- `data/processed/features_matches.parquet`: completed matches, features and `target`
- `data/processed/features_fixtures.parquet`: upcoming fixtures and features (no target)
- `data/processed/feature_schema.json`: feature groups, parameters and build timestamp

Every feature is computed by **`src.features.build.build_features`**. Training rows and live predictions use this same function, and a test checks that a match gets identical features whether it is treated as a completed match or an upcoming fixture.

`feature_schema.json` also stores a hash of the match tables. Every consumer checks it and stops if the pipeline has run since the last feature build.

## 1. Point-in-time rule (no leakage)

Each match has two timestamps (`src/features/timing.py`):

| | kickoff time known (2019-20+) | date only (before 2019-20) |
|---|---|---|
| **cutoff**: when we predict | kickoff | 00:00 on the match date |
| **available_at**: when its result became known | kickoff + 150 min | 00:00 the next day |

A past result may be used for a target **only if `available_at ≤ cutoff`**. Consequences:
- A match never sees its own result, because its `available_at` is after its own `cutoff`.
- Date-only matches on the same day are simultaneous: none can see another's result.
- With kickoff times, a 12:30 result *is* used by a 17:30 match the same day. This is realistic: it was known by then.
- `prediction_cutoff_utc` can move the cutoff earlier, e.g. to predict two days ahead. A cutoff after kickoff is rejected.

The **timeline engine** (`src/features/timeline.py`) enforces this rule in one place. It walks through targets in cutoff order and feeds each processor the results that have become available. Processors never see a result before it was known, so they can't leak even if their own logic has a bug. Targets are passed to the engine **without** outcome columns.

## 2. Feature groups

160 features in 8 groups (`src/features/feature_sets.py`). *Core* = every group except `advanced`. *Enhanced* = core + `advanced`.

| group | n | examples | notes |
|---|---|---|---|
| `form_goals` | 55 | `home_ppg_last5`, `away_gd_avg_last10`, `home_weighted_ppg`, `home_unbeaten_streak`, `ppg_diff_last5` | windows of 3, 5 and 10 matches |
| `elo` | 4 | `home_elo`, `elo_diff`, `elo_home_expected_score` | see §3 |
| `venue` | 10 | `home_venue_ppg` (home team at home), `away_venue_win_rate` (away team away) | last 10 matches at that venue |
| `h2h` | 5 | `h2h_n`, `h2h_home_ppg`, `h2h_home_gd_avg` | last 6 meetings at either venue, from the current home team's point of view |
| `attack_defence` | 22 | `home_shots_for_avg`, `away_sot_against_avg`, `home_shot_conversion`, `home_clean_sheet_rate`, `exp_goals_proxy_home` | last 10 matches |
| `standings` | 10 | `home_league_position`, `away_season_ppg`, `position_diff` | league table as of the cutoff |
| `context` | 8 | `home_days_since_last_match`, `home_matches_last_window_days`, `home_is_promoted`, `no_crowd` | Premier League matches only |
| `advanced` | 46 | `home_xg_for_avg`, `away_xg_against_avg`, `home_finishing_overperformance`, `possession_diff`, `xg_diff` | last 5 matches that have FPL stats; 2024-25 onward |

Not features, by design: betting odds (benchmark only), FPL's own Elo (unclear timing), and any statistic from the match being predicted.

## 3. Elo ratings (`src/features/elo.py`)

Home expected score, counting a win as 1 and a draw as ½:

$$E_H = \frac{1}{1 + 10^{-(R_H + \text{HFA} - R_A)/400}}$$

After the match, with actual home score $S \in \{1, 0.5, 0\}$:

$$\Delta = K \cdot G \cdot (S - E_H), \qquad R_H \leftarrow R_H + \Delta, \qquad R_A \leftarrow R_A - \Delta$$

- **K = 20** sets how fast ratings react.
- **G** is the goal-difference multiplier: 1 for a margin of 0 or 1, 1.5 for 2, and (11 + margin)/8 for 3 or more.
- **HFA = 50**, estimated from the training seasons only. The home team's average score was 0.570, and $400\log_{10}(0.570/0.430) \approx 49$.
- **Zero-sum:** the two teams move by equal and opposite amounts, so the league's average rating stays at 1500.
- **Promoted clubs** start at the average final rating of the clubs they replace, which keeps the league total unchanged.
- **Season regression** toward the mean is available but set to 0.

Snapshots are taken **before** each update (pre-match ratings), and a test checks this explicitly.

**Burn-in:** every club starts at 1500 in August 2010, so 2010-11 ratings are still converging, and 2010-11 also has incomplete history for the other groups. The recommendation for Phase 3 is to keep 2010-11 as history only and not use it as training rows.

## 4. Other definitions

- **Weighted form:** points per game weighted by $0.5^{\text{age}/3}$, where age = 0 for the latest match (half-life of 3 matches).
- **Ratios use sums, not means of ratios:** conversion = Σ goals / Σ shots over the window. A mean of per-match ratios would let a 1-shot, 1-goal match count as 100%.
- **Attack vs defence:** `exp_goals_proxy_home` = (home team's goals scored per match + away team's goals conceded per match) / 2. The xG version works the same way.
- **Finishing overperformance:** mean of (goals − xG). A positive value usually *regresses* toward 0, so it can predict a drop in future goals.
- **Standings:** ranked by points, then goal difference, then goals scored. A team that hasn't played yet this season has no position (NaN).

## 5. Missing history

With no prior matches, rolling features are **NaN, never 0**, and the count features (`*_n_last*`, `*_venue_n`, `*_adv_n`, `h2h_n`, `*_season_played`) are 0. This applies to every club in its first 2010-11 matches, to clubs absent from the Premier League for more than 10 years, and to advanced stats before 2024-25. The model handles NaN in Phase 3, either natively in XGBoost or by imputation together with the count features.

Windows run across season boundaries. A promoted club's "last 10 matches" can therefore be Premier League matches from years ago. `*_days_since_last_match` shows how stale they are, and `*_is_promoted` flags the situation; Elo deals with it through the inherited rating.

## 6. Known limitations

- **Rest days are capped at 21** (`rest_days_cap`). Recovery matters over days, not years; uncapped, a club returning after years away (Cardiff 2018: 1,553 days) was an extreme outlier that broke log-link models in Phase 3. Staleness is covered by `is_promoted` and Elo.
- **Rest days and congestion count Premier League matches only.** Cup and European fixtures aren't in the data, so the fatigue of teams playing in Europe is understated.
- **Distant fixtures:** features for a fixture months away reflect today's data, and its "days since last match" is large. Phase 5 should only predict fixtures close to kickoff.
- **No historical player-availability data** exists in any source.
- **`no_crowd` is approximate:** a few December 2020 matches had up to 2,000 fans.

## 7. Tests

- `tests/test_features_leakage.py`, covering:
  - changes to future matches
  - changes to a match's own stats
  - simultaneous date-only and same-kickoff matches
  - an engine-level invariant (each fed result finished before the cutoff)
  - early prediction cutoffs
  - fixture/training parity
  - duplicate and incomplete inputs
- `tests/test_features_correctness.py`, covering:
  - Elo maths, pre-match snapshots, inheritance by promoted clubs, conservation of the rating total
  - home/away assignment and venue filtering
  - ratio-of-sums calculations
  - NaN handling
  - standings, head-to-head perspective and feature-group coverage

The leakage tests were checked by deliberately injecting leaks (a match duration of 0, and same-day availability); the leakage tests failed both times, as they should.
