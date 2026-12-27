# Dashboard (Phase 6)

```
streamlit run src/dashboard/app.py
```

The dashboard opens at http://localhost:8501. It reads files the pipeline has already produced and never fits a model. Predictions go through the same hash-checked engine as `python -m src.predict.predict`. To show the latest results, refresh the data first with `python -m src.data.pipeline` and `python -m src.features.build`.

If data or models are missing, out of date or altered, the app says what is wrong and which command fixes it. The header shows the model version and data age, and "Data and model status" shows whether each model file is the registered one. Warnings appear when a source is more than 24 hours old, a past match has no result after 72 hours, or the last scheduled refresh failed.

| Tab | Shows |
|---|---|
| Next matches | Each club's next fixture: win/draw/win bars, expected goals, a scoreline-probability grid and the most likely scores |
| Team ratings | Current Elo for all 20 clubs, and rating history for up to 4 clubs |
| Model performance | Test-set headline numbers, every model before and on the test seasons, and reliability (calibration) charts |
| Forward test | The 2026-27 registration and progress. Scores appear only after `python -m src.predict.forward_eval` has been run; the dashboard never scores the forward test itself |
| Prediction log | The last forecast before kickoff for each match and model, with the result and log loss once played. The average covers the production model only |
| How it works | A short methodology summary |

Code layout:
- `src/dashboard/data.py`: plain pandas functions, unit-tested in `tests/test_dashboard.py`.
- `src/dashboard/app.py`: layout and charts only.
- `.streamlit/config.toml`: a fixed light theme.

Chart colours:
- Home win, draw and away win use the first three slots of a palette that was checked to stay distinguishable for colour-blind readers.
- Probabilities in the scoreline grid use a single blue scale.
- Every chart has hover values, and the main ones also have a table view.
