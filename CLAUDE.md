# CLAUDE.md

Guidance for AI assistants working in this repository.

## Project

PitchPredict predicts EPL match outcomes as probabilities (0 = away win, 1 = draw, 2 = home win). The owner is a CS/Math student building a portfolio project: explain important technical and mathematical choices, and keep the code simple.

Work proceeds in phases (see README). Do not start a phase until the previous one is validated and the owner agrees.

## Commands

- Python: `.venv/Scripts/python.exe` (Windows venv, Python 3.13)
- Pipeline: `python -m src.data.pipeline [--skip-download|--force-download]`
- Features: `python -m src.features.build` (after the pipeline finishes, never at the same time)
- Restore frozen models on a new machine: `python -m src.predict.production --restore`
- Models: `python -m src.models.train`
- Predict: `python -m src.predict.predict`; forward test: `python -m src.predict.forward_eval`
- Scheduled refresh (download, check, features, forecast): `python -m src.predict.refresh`
- Lint: `python -m ruff check .` and `python -m ruff format .`
- Dashboard: `streamlit run src/dashboard/app.py`
- Tests: `python -m pytest -q`
- Run modules from the repo root with `python -m src....`. Imports use the `src.` prefix.

## Rules

- **No leakage:** a match's features may only use data from strictly before its kickoff. When `kickoff_time_known` is false, treat all matches on the same date as simultaneous. Never use a match's own stats, result or final standings as its features. The `fpl_*_elo` columns are not safe features.
- **Never shuffle** match data. Splits are chronological. The Phase 4 test set (2024-25, 2025-26) was never used for tuning, calibration or feature selection before its one-time evaluation (run 2026-12-18). Since then, by owner decision, it is ordinary training and tuning data, and 2026-27 is the untouched holdout (see Forward test).
- **Stale features stop everything:** code that reads feature tables must go through `load_model_table` or call `assert_features_current`.
- **Forecast records are permanent:** write them only through `src/predict/records.py`. Never edit or delete `prediction_log.csv` or anything in `reports/predictions/records/`.
- **The refresh never trains, restores or scores.** Keep `refresh.py` free of all three.
- `requirements-app.txt` must stay a subset of `requirements.txt` (the Docker image and scheduled job use it).
- **Missing stays NA.** Never fill missing statistics with zero.
- **Team names** go through `src/data/teams.py`. Unknown names must raise an error, never pass through silently.
- **Source precedence:** Football-Data > FPL Core Insights. Kaggle is used only for cross-checking. Log conflicts; don't silently overwrite.
- **Betting odds (`odds_*`) are benchmark only.** Never use them as model features unless `features.use_market_odds` is true for a separate, clearly labelled experiment.
- Raw files in `data/raw/` are stored exactly as downloaded. Don't edit them.
- Never commit raw data (`data/raw/` is git-ignored except the manifest), processed data, credentials, or trained models.
- Settings belong in `config.yaml`, not hard-coded.
- Don't fabricate metrics. Report only numbers produced by running code.
- Don't push to GitHub without the owner's approval. The owner pushes; commit locally only.
- Commit messages must not mention Claude: no Co-Authored-By or other attribution lines.
- **Forward test:** 2026-27 is the new holdout. Never fit, tune or choose anything using 2026-27 results. Never overwrite `reports/forward/forward_protocol.json` or `models/production/` (`--force --reason`) without the owner's approval. Re-registration is impossible once any forward result exists. Interim results change nothing.

## Layout

- `src/data/download.py`: cached downloads plus `data/raw/download_manifest.json`
- `src/data/football_data.py`, `src/data/fpl.py`, `src/data/kaggle.py`: per-source loaders
- `src/data/merge.py`: join on (season, home_team, away_team); splits completed matches from upcoming fixtures
- `src/data/quality.py`, `src/data/validation.py`: reports and checks
- `src/features/timeline.py`: the ONLY place results are fed to feature code (point-in-time rule). New features = a new processor plugged into `build.py`, never a separate code path
- `src/features/feature_sets.py`: every feature must belong to exactly one group
- `src/models/train.py`: core code must never touch test seasons (`assert_no_test_rows`). Tune with `expanding_folds`; if a best value sits on a grid edge, extend the grid
- `src/models/test_eval.py`: the ONE-TIME test evaluation. Never run it, or change `reports/models/test_protocol.json`, without the owner's explicit approval. Never tune anything in response to test results
- `src/predict/`: `production.py` freezes models and registers the forward test, `engine.py` is the single prediction path (hash-checked), `predict.py` predicts each team's next fixture only, `records.py` writes permanent forecast records, `refresh.py` is the scheduled job, `forward_eval.py` scores 2026-27
- `src/dashboard/`: `data.py` holds all logic (tested), `app.py` only layout. The dashboard never fits models or scores the forward test
- `src/models/estimators.py`: always get probabilities via `proba_in_class_order`
- `docs/data_dictionary.md`, `docs/data_sources.md`, `docs/features.md`, `docs/models.md`, `docs/dashboard.md`, `docs/deployment.md`, `docs/audit.md`: keep these updated whenever the schema changes
