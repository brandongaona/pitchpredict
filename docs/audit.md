# Repository audit, December 2026

Each suspected problem was reproduced on real data or with a small script before anything was changed. Every fix except the documentation ones has a regression test in `tests/test_audit_regressions.py`.

The one-time test was not run again, no 2026-27 result was used, and the frozen models and both protocols are unchanged.

## Checked and sound

| Area | Evidence |
|---|---|
| Leakage | For eight match dates between 2011 and 2026, features were rebuilt with every later result physically removed. All 160 features matched the stored values. |
| Chronological splits | In every core fold, the last training cutoff is before the first validation cutoff. Train, validation and test do not overlap. |
| Team mappings | 42 spellings map to 42 clubs. All 920 Football-Data matches since 2024-25 pair with an FPL match on the same day. |
| Duplicates | None. No club plays twice within two days. |
| Rebuild | Rebuilding all tables from the same raw files in a fresh clone gave identical data and features. |
| Full rerun | Training and the 2018-24 evaluation were repeated in the clone. Every committed metric came back to within 0.000001, apart from the enhanced-model table changed below. |
| Inference | A match gets the same features as a fixture and as a completed row. Predictions logged on 18 December differ from those at kickoff by at most 0.002, because other results move the league table in between. |

## Fixed

| Problem | Effect | Fix |
|---|---|---|
| Out-of-date features were accepted silently | On 22 December the feature build finished before the pipeline had written 10 new results. The interim forward report then covered 150 matches instead of 160, and the dashboard showed old data. | Feature files record a hash of the match tables. Training, prediction, evaluation and the dashboard stop if it differs. |
| Production models could not be recreated from a fresh clone | Prediction and the dashboard could not run on any other machine. | `python -m src.predict.production --restore` refits them and checks the registered prediction fingerprint. |
| `src.models.evaluate` overwrote the test protocol | Re-running a documented command would have reset the executed protocol to "awaiting confirmation". | The protocol is kept once test results exist. |
| Enhanced-model tuning used gameweek order | Two postponed matches were used to fit a model that was validated on earlier matches. | Fitting matches must also have been played before the validation block. The chosen penalty (100) and the final model do not change; its cross-validated gain over the base model moves from 0.0017 to 0.0025. |
| The forward test crashed on a match without odds | Happens when FPL publishes a result before Football-Data. | The bookmakers are scored on the matches that have odds; the models keep every match. |
| Re-running the predictor double-counted matches | The dashboard's average log loss would be wrong. | Only the latest prediction per match and model counts. |
| A season downloaded midway was never completed | After moving the config to 2027-28, 2026-27 would have stayed as it was in December. | Past seasons are downloaded again if the copy predates 1 August after the season. |
| The README said Python 3.11 | The pinned NumPy, SciPy, scikit-learn and XGBoost need 3.12. | Corrected. |

## Reviewed and left alone

- **XGBoost depends slightly on thread count.** The code fixes it at 4 threads, which reproduces the committed results. With 1 to 3 threads, validation log loss moves by up to 0.0002. No other model is affected.
- **Calibration.** Calibration error is never exactly zero in a finite sample, so it is compared with simulations from a perfectly calibrated model (`python -m src.models.calibration`). On 2018-24 nothing stands out. On the test seasons only the ensemble's draws do (23.2% predicted, 25.9% observed, p = 0.02), one of nine test-season comparisons. Recalibration made held-out scores worse in Phase 4, and the production models are frozen, so nothing was changed.
- **Elo home advantage (50 points)** was estimated on 2011-22, which includes the tuning seasons. It does not touch the test seasons.
- **`features.use_market_odds`** is a reserved setting: no code reads it, and odds are always excluded.
