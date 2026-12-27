# Data sources

Download timestamps, URLs and SHA-256 hashes for every raw file are in `data/raw/download_manifest.json`, which the downloader writes. Sources were inspected on 2026-12-17.

## 1. Football-Data.co.uk (primary)

- **URL pattern:** `https://www.football-data.co.uk/mmz4281/{YYZZ}/E0.csv` (e.g. `2526` = 2025-26). Index page: https://www.football-data.co.uk/englandm.php
- **Used for:** results, dates, kickoff times, core match statistics and betting odds for 2010-11 through the current season.
- **Raw files:** `data/raw/football_data/EPL_{start}_{end}.csv`, stored byte-for-byte as downloaded. Like all raw data, they are not committed to git; the pipeline downloads them.
- **Notes from inspection:**
  - Dates are `dd/mm/yy` in some seasons and `dd/mm/yyyy` in others. Both are parsed explicitly.
  - `Time` (kickoff, UK local time) exists from 2019-20 onward only. All 910 matches that overlap with FPL agree on UTC kickoff except 4 that differ by 10-15 minutes (delayed kickoffs) or by an FPL data-entry error. This confirms the timezone conversion.
  - The 2014-15 file has a trailing blank row, which is dropped.
  - Odds columns vary by season as bookmakers are added and removed. The market average is `BbAv*` up to 2018-19 and `Avg*` afterwards. `HxG`/`AxG` appear only in 2026-27 and are not used.
  - The file for the current season contains only completed matches.
- **License/terms:** free to download for personal and research use. The site asks to be credited as the source. Check the site's terms before redistributing.

## 2. FPL Core Insights (supplementary)

- **Repository:** https://github.com/olbauday/FPL-Core-Insights (branch `main`). Raw files are read from `https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/...`.
- **Used for:** advanced team match stats (xG, possession, passing, defensive actions) and the upcoming fixture list.
- **Coverage:** 2024-25, 2025-26 and 2026-27 only. The repository has no data for earlier seasons.
- **Layout by season** (as actually found in the repository):

  | season | matches | teams |
  |---|---|---|
  | 2024-2025 | `matches/matches.csv` (one file) | `teams/teams.csv` |
  | 2025-2026 | `By Tournament/Premier League/GW{1..38}/matches.csv` | `teams.csv` |
  | 2026-2027 | `By Tournament/Premier League/GW{1..38}/matches.csv` (includes unplayed fixtures with `finished=False`) | `teams.csv` |

  In these seasons `fixtures.csv` is byte-identical to `matches.csv` and is not downloaded.
- **Schema notes:**
  - `home_team`/`away_team` hold the FPL team **`code`**, which stays the same across seasons. They do not hold the per-season `id`.
  - `kickoff_time` is UTC. The 2025-26 values carry `+00:00`; the other seasons have no timezone.
  - 2025-26 adds a `tournament` column, and 2026-27 adds tracking-data columns (distance, sprints) that are entirely empty so far.
  - `tackles_won_pct` is empty in 2026-27.
  - `home_team_elo`/`away_team_elo` are blank for unplayed fixtures, and it isn't documented whether they are pre- or post-match. They are not used as features.
  - `stats_processed=False` on some finished 2025-26 matches still comes with plausible stats. It appears to be an internal flag of the source's own pipeline.
- **Known conflicts:** 6 finished matches have a score that disagrees with Football-Data (e.g. FPL 2-0 vs. actual 2-2). The Kaggle data agrees with Football-Data on every one it covers. Football-Data is kept, and FPL stats for those matches are set to NA.
- **License:** **the repository has no license file.** Redistribution rights are unclear, so raw FPL files are git-ignored and not committed.

## 3. Kaggle: EPL match data 2000-2025 (cross-check only)

- **URL:** https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025
- **Download:** the public API endpoint `https://www.kaggle.com/api/v1/datasets/download/marcohuiii/english-premier-league-epl-match-data-2000-2025` currently works without logging in. If it stops working, download the zip from the dataset page while signed in to Kaggle and save it as `data/raw/kaggle/epl_match_data_2000_2025.zip`. The pipeline skips the cross-check if the file is absent.
- **Contents:** `epl_final.csv`, 9,380 matches from 2000-01 to 2025-05-05 with 22 columns. It is a renamed subset of Football-Data columns, so it adds no new information.
- **Used for:** cross-checking Football-Data scores and dates. Because it derives from Football-Data, this catches parsing and merging mistakes on our side, not errors in the original source. Result: 5,670 overlapping matches, 0 disagreements.
- **License:** "Other (specified in description)" on Kaggle. Raw files are git-ignored.

## 4. DataHub: football/english-premier-league (not used)

- **URL:** https://datahub.io/football/english-premier-league
- A repackaged mirror of Football-Data.co.uk (`season-YYZZ.csv`, 1993-94 to 2025-26). It adds nothing beyond source 1, so it is not downloaded.

## Source precedence

1. Football-Data.co.uk: results, dates, kickoff times, core stats, odds.
2. FPL Core Insights: advanced stats and gameweek; results only for matches Football-Data has not published yet; upcoming fixtures.
3. Kaggle: validation only, never merged.

Every disagreement is written to `reports/data_quality/source_conflicts.csv` with the resolution applied.

## Known limitations

- **No advanced stats before 2024-25.** Models that use xG or possession can only train on about 2.4 seasons.
- **No kickoff times before 2019-20.** Point-in-time features must treat same-date matches as simultaneous.
- **COVID seasons.** Matches from June 2020 through 2020-21 were mostly played without crowds, which weakens home advantage. This is worth a season-level feature or a check in Phase 2/4.
- **No historical, point-in-time player-availability data** in any source.
