# PitchPredict

A machine-learning system that predicts English Premier League match outcomes. For each match it gives **probabilities** for away win (0), draw (1) and home win (2). It uses historical results, team-strength ratings and advanced match statistics, and is evaluated chronologically to avoid look-ahead bias.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Data ingestion, standardization, validation, EDA | **Done** |
| 2 | Point-in-time feature engineering (form, Elo, venue, H2H) and leakage tests | **Done** |
| 3 | Models: Dummy, multinomial logistic regression, XGBoost, Poisson | **Done** |
| 4 | Chronological evaluation, calibration, ablations | **Done** (test log loss 1.011, market 0.993; see docs/models.md) |
| 5 | Prediction engine for upcoming fixtures | **Done**: production Poisson + forward test registered |
| 6 | Streamlit dashboard | **Done**: `streamlit run src/dashboard/app.py` |

## Data

| Source | Coverage | Role |
|---|---|---|
| [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) | 2010-11 to now | Primary: results, core stats, kickoff times, odds |
| [FPL Core Insights](https://github.com/olbauday/FPL-Core-Insights) | 2024-25 to now | xG, possession, passing, defensive stats; upcoming fixtures |
| [Kaggle EPL 2000-2025](https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025) | 2000-01 to May 2025 | Cross-check of results only |

Details, schema notes, licenses and limitations: [docs/data_sources.md](docs/data_sources.md). Column definitions: [docs/data_dictionary.md](docs/data_dictionary.md). The latest quality report is [reports/data_quality/summary.md](reports/data_quality/summary.md).

## Setup

Requires Python 3.11+ (developed on 3.13).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproduce the data pipeline

```powershell
python -m src.data.pipeline            # download (cached) -> standardize -> merge -> reports
python -m src.data.pipeline --skip-download
python -m src.data.pipeline --force-download
python -m src.features.build           # point-in-time features (Phase 2)
python -m src.models.train             # tune + train + validate models (Phase 3)
python -m src.models.evaluate          # out-of-sample evaluation + test protocol (Phase 4)
python -m src.predict.predict          # predict each team's next fixture (Phase 5)
python -m src.predict.forward_eval     # score the 2026-27 forward test (Phase 5)
streamlit run src/dashboard/app.py     # dashboard (Phase 6, see docs/dashboard.md)
python -m pytest
```

Outputs:
- `data/processed/matches.parquet`: completed matches with the `target` label
- `data/processed/fixtures_upcoming.parquet`: scheduled matches, with no outcome columns
- `data/processed/features_matches.parquet`, `features_fixtures.parquet`, `feature_schema.json`: model-ready features (see [docs/features.md](docs/features.md))
- `models/` (git-ignored) and `reports/models/phase3_summary.md`: trained models and comparison (see [docs/models.md](docs/models.md))
- `reports/data_quality/`: missing-value rates, coverage by season, source conflicts, and the Kaggle cross-check

To execute the EDA notebook:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
```

## Project layout

```
config.yaml            settings: seasons, URLs, paths, source precedence
src/config.py          config loading, paths, logging
src/data/              download, per-source standardization, team names, merge, validation, quality
src/features/          timeline engine, Elo, team form, league context, feature groups
src/models/            splits, metrics, estimators, stacked enhanced model, training
data/raw/              files exactly as downloaded, plus download_manifest.json
data/interim/          per-source standardized tables
data/processed/        merged match and fixture tables
docs/                  data sources and data dictionary
notebooks/             exploratory analysis
reports/               generated reports
tests/                 pytest suite
```

## Methodology principles

- **No data leakage.** Features for a match may only use information available before kickoff. Phase 2 enforces this with automated tests.
- **Chronological evaluation only.** Match data is never shuffled.
- **Betting odds are a benchmark, not a feature.** The core model learns from football data only. Market odds are the yardstick it is compared against. Adding odds as features is reserved for a separate experiment.
- **Raw data is not committed.** The pipeline re-downloads it; `data/raw/download_manifest.json` records URLs, timestamps and hashes.
- **Missing is not zero.** Statistics a source doesn't cover stay missing.
- **Documented source precedence.** Every disagreement between sources is logged.
