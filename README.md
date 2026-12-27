# PitchPredict

PitchPredict forecasts English Premier League matches as **probabilities**: home win, draw and away win, plus expected goals and the most likely scorelines. It covers the full path from raw data to a dashboard, and it is built so that its reported accuracy can be trusted: features only use information available before kickoff, and the final test was written down in advance and run once.

## Results

One-time test on the 2024-25 and 2025-26 seasons (760 matches), with every model trained only on 2011-12 to 2023-24. Lower is better for log loss and Brier score.

| Model | Log loss | Brier | Accuracy |
|---|---|---|---|
| Bookmakers (benchmark, never an input) | 0.993 | 0.594 | 51.8% |
| Poisson goals model (now in production) | 1.005 | 0.602 | 50.3% |
| Logistic regression, Elo only | 1.010 | 0.606 | 49.6% |
| **Ensemble (headline, chosen before the test)** | **1.011** | **0.606** | **50.5%** |
| Logistic regression, 114 features | 1.012 | 0.607 | 50.5% |
| XGBoost | 1.025 | 0.614 | 49.2% |
| Base rates only | 1.082 | 0.656 | 41.7% |

- **It learns real signal.** The ensemble beats base rates by 0.071 log loss (95% CI 0.044 to 0.097), about 79% of the distance from base rates to the bookmakers.
- **It does not beat the bookmakers.** They are ahead by 0.019 (95% CI 0.009 to 0.028).
- **Team strength is most of it.** A single Elo rating difference does about as well as 114 features.
- **The test seasons were hard for everyone.** Log loss on 2018-24 was 0.962 for the ensemble and 0.947 for the bookmakers. Both got worse by a similar amount as home wins fell and draws rose.

The headline stays the ensemble because it was chosen before the test. Poisson scored better *on* the test (by 0.006, 95% CI 0.002 to 0.010), and that result helped it become the production model. Its clean check is therefore the live 2026-27 season, below.

![Reliability curves for the ensemble and bookmakers, 2018-19 to 2023-24](reports/models/figures/reliability.png)

**Calibration.** On 2018-24, calibration error is no larger than chance alone would produce, for every outcome. On the test seasons, home wins and away wins also pass, but the ensemble under-predicts draws: 23.2% predicted against 25.9% observed (p = 0.02). Numbers: [calibration_audit.csv](reports/models/calibration_audit.csv).

### Live forward test

The production model (v1) and a challenger with a Dixon-Coles draw correction (v2) were frozen on 18 December 2026, before any 2026-27 match was scored. v2 replaces v1 only if, over all 380 matches, the 95% interval for its improvement excludes zero. Interim scores change nothing. Rules: [forward_protocol.json](reports/forward/forward_protocol.json).

## How it works

```mermaid
flowchart LR
    A[Football-Data.co.uk<br/>results, stats, odds] --> C[Clean, map teams,<br/>merge, validate]
    B[FPL Core Insights<br/>fixtures, xG] --> C
    C --> D[Timeline engine<br/>point-in-time features]
    D --> E[Train, tune,<br/>evaluate]
    E --> F[Frozen production<br/>model]
    D --> G[Prediction engine]
    F --> G
    G --> H[Command line<br/>and dashboard]
```

1. **Data.** Every completed season from 2010-11 to 2025-26 has exactly 380 matches and 20 clubs, with no duplicates. Unknown team names raise an error, and disagreements between sources are logged.
2. **Features.** The timeline engine replays history in order. A result can only be used once the match has finished, and training rows and upcoming fixtures go through the same code. The 160 features cover Elo, form, shots, venue, head-to-head, league table, rest and xG.
3. **Models.** The production model fits two Poisson regressions, one per team's goals. Multiplying them gives the probability of every scoreline, and adding those up gives win, draw and loss.
4. **Evaluation.** Hyperparameters were tuned on expanding windows (train on the past, validate on the next season). Data is never shuffled.

| Path | Contents |
|---|---|
| `src/data/` | Download, cleaning, team names, merging, quality reports |
| `src/features/` | Timeline engine, Elo, form, league context |
| `src/models/` | Training, metrics, calibration, evaluation, one-time test |
| `src/predict/` | Frozen models, prediction engine, forward test |
| `src/dashboard/` | Streamlit app |
| `tests/` | Leakage, correctness, edge-case and regression tests |
| `docs/`, `reports/` | Methodology and generated results |
| `config.yaml` | All settings |

## Installation

Requires **Python 3.12 or newer** (developed on 3.13, Windows) and an internet connection for the data.

```powershell
git clone https://github.com/brandongaona/pitchpredict.git
cd pitchpredict
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

Data and trained models are not in the repository. Build them once, **in this order, waiting for each to finish**:

```powershell
python -m src.data.pipeline
python -m src.features.build
python -m src.predict.production --restore
```

The last command refits the registered models and keeps them only if they reproduce the registered predictions.

## Usage

```powershell
python -m src.predict.predict          # each club's next match
streamlit run src/dashboard/app.py     # dashboard at http://localhost:8501
python -m pytest                       # tests
```

To refresh with new results, run the pipeline and then the feature build again. If the features are out of date, the tools stop and say so.

| Command | Purpose |
|---|---|
| `python -m src.models.train` | Tune and train every model |
| `python -m src.models.evaluate` | Reproduce the 2018-24 evaluation, figures and ablations |
| `python -m src.models.calibration` | Calibration audit of saved predictions |
| `python -m src.predict.forward_eval` | Score the 2026-27 forward test so far |

## Limitations

- **Draws are close to unpredictable here.** The production model never made a draw its top pick on the test seasons, and draw probabilities barely separate drawn matches from the rest.
- **No team news.** Injuries, suspensions, lineups, transfers and manager changes are not in the data. Bookmakers price them in.
- **Premier League matches only.** Cup and European fixtures are missing, so rest and fatigue are understated.
- **Little xG history.** It starts in 2024-25, and the xG model showed no measurable benefit on 2025-26.
- **Points deductions are not modelled**, so league-position features differ from the official table in affected seasons such as 2023-24.
- **2018-22 scores are slightly optimistic.** Those seasons also chose the hyperparameters. The 2024-26 test does not have this problem.
- **XGBoost results depend slightly on CPU threads.** The code uses 4; a machine with fewer may see log loss move by about 0.0002.
- **Restoring models was verified on Windows with the pinned versions.** Another platform, or a later correction to the source data, may fail the check, in which case nothing is saved.

This is a forecasting project, not betting advice.

## Future improvements

- Decide v1 against v2 when the 2026-27 season ends.
- Add team news and European fixtures, if a source with reliable pre-match timestamps can be found.
- Simplify the features: dropping the 55 form features looked slightly better, but not significantly, on the test.
- Revisit xG once several seasons exist.
- Test a clearly separate model that uses betting odds.
- Run the tests automatically on each push.

## Data sources and further reading

Data: [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) (primary), [FPL Core Insights](https://github.com/olbauday/FPL-Core-Insights) (fixtures and advanced stats), and a [Kaggle dataset](https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025) used only to cross-check scores. See [data sources](docs/data_sources.md) for terms.

More detail: [features](docs/features.md), [models and evaluation](docs/models.md), [dashboard](docs/dashboard.md), [data dictionary](docs/data_dictionary.md), [audit](docs/audit.md).
