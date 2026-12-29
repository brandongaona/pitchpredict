# PitchPredict

[![CI](https://github.com/brandongaona/pitchpredict/actions/workflows/ci.yml/badge.svg)](https://github.com/brandongaona/pitchpredict/actions/workflows/ci.yml)

PitchPredict forecasts English Premier League matches as **probabilities**: home win, draw and away win, plus expected goals and the most likely scorelines. It covers the full path from raw data to a dashboard, and it is built so that its reported accuracy can be trusted: features only use information available before kickoff, and the final test was written down in advance and run once.

## Dashboard

**Upcoming matches**, forecast by the frozen production model (captured 29 December 2026):

![Win, draw and loss probabilities for each club's next match](docs/images/next-matches.jpg)

**One match in detail:** expected goals and the chance of every scoreline.

![Scoreline probability grid and most likely scores for Hull v Leeds](docs/images/match-detail.jpg)

**Model performance:** every model against the bookmakers, before and on the test seasons.

![Log loss of each model on 2018-24 and on the 2024-26 test](docs/images/model-performance.jpg)

To run it yourself, see [Installation](#installation).

## Results

Three kinds of evidence appear in this project, and they aren't equally strong:

| Kind | What it is | How far to trust it |
|---|---|---|
| **One-time test** | 2024-25 and 2025-26, rules written first, run once | The headline: a fair estimate for those two seasons |
| **Historical and exploratory** | 2018-24 out-of-sample scores, ablations, the xG and Dixon-Coles experiments | Useful for understanding, slightly optimistic |
| **Prospective** | The 2026-27 forward test, still running | The strongest, but there is no conclusion until the season ends |

### One-time test

On the 2024-25 and 2025-26 seasons (760 matches), every model was trained only on 2011-12 to 2023-24. Lower is better for log loss and Brier score.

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

### Live forward test (prospective)

The production model (v1) and a challenger with a Dixon-Coles draw correction (v2) were frozen on 18 December 2026, before any 2026-27 match was scored. v2 replaces v1 only if, over all 380 matches, the 95% interval for its improvement excludes zero. Interim scores change nothing. Rules: [forward_protocol.json](reports/forward/forward_protocol.json).

What protects it:

- Each model file's hash is checked every time it is loaded, and its predictions on a past season must match a stored fingerprint.
- The scheduled refresh can't train a model or score a match. A test fails if it tries.
- Forecasts are written once, before kickoff, to files that are never edited. Each records the model version, the data used and when it was made.
- The final score doesn't depend on those records: every match is re-predicted by the frozen models under the registered rules.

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
    G --> I[Permanent<br/>forecast records]
    I --> H[Dashboard]
    G --> H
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
| `src/predict/` | Frozen models, prediction engine, scheduled refresh, forecast records, forward test |
| `src/dashboard/` | Streamlit app |
| `tests/` | Leakage, correctness, edge-case and regression tests |
| `docs/`, `reports/` | Methodology and generated results |
| `.github/workflows/`, `Dockerfile`, `compose.yaml` | Automated tests, scheduled forecasts, containers |
| `config.yaml` | All settings |

## The maths

**Team strength (Elo).** Before a match, the home side's expected score (win = 1, draw = ½) is

$$E_H = \frac{1}{1 + 10^{-(R_H + 50 - R_A)/400}}$$

where 50 points is home advantage. Afterwards both ratings move by $20 \cdot G \cdot (S - E_H)$ in opposite directions, where $S$ is the actual score and $G$ grows with the winning margin.

**Goals (Poisson).** Two regressions predict each side's average goals from the features $x$:

$$\lambda_H = e^{\beta_H \cdot x}, \qquad \lambda_A = e^{\beta_A \cdot x}, \qquad P(i, j) = \frac{\lambda_H^i e^{-\lambda_H}}{i!} \cdot \frac{\lambda_A^j e^{-\lambda_A}}{j!}$$

Adding up $P(i, j)$ over $i > j$, $i = j$ and $i < j$ gives the home-win, draw and away-win probabilities. An L2 penalty keeps the coefficients small.

**Draw correction (challenger only).** Dixon-Coles multiplies the 0-0, 1-0, 0-1 and 1-1 probabilities by a factor controlled by one parameter, $\rho = -0.037$, which moves a little probability towards draws.

**Scoring.** Log loss is the average of $-\log p(\text{what happened})$, so confident mistakes cost the most. Models are compared on the same matches, with bootstrap confidence intervals.

Full derivations: [features](docs/features.md) and [models](docs/models.md).

## Installation

Requires **Python 3.12 or newer** (tested on 3.12 and 3.13, Windows and Linux) and an internet connection for the data.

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
python -m src.predict.refresh          # new results, then record new forecasts
python -m src.predict.predict          # show each club's next match
streamlit run src/dashboard/app.py     # dashboard at http://localhost:8501
python -m pytest                       # tests
```

`refresh` downloads, checks the data, rebuilds features and predicts, in that order. If anything looks wrong it stops, keeps the last good data and writes no forecast. Running it twice adds nothing.

| Command | Purpose |
|---|---|
| `python -m src.models.train` | Tune and train every model |
| `python -m src.models.evaluate` | Reproduce the 2018-24 evaluation, figures and ablations |
| `python -m src.models.calibration` | Calibration audit of saved predictions |
| `python -m src.predict.forward_eval` | Score the 2026-27 forward test so far |

### Docker

```powershell
docker compose run --rm setup       # once: data, features, verified models
docker compose up -d dashboard      # http://localhost:8501
docker compose run --rm refresh     # new results and forecasts
```

The image contains code and published results only. Raw data and models stay in local volumes.

### Automation and deployment

- **Tests** run on every push and pull request, on Windows and Linux, without downloading any data.
- **Scheduled forecasts** are a GitHub workflow that is switched off until the repository owner enables it.
- **The dashboard** isn't publicly hosted yet. The Docker setup includes an HTTPS proxy and a daily refresh with backups for a small server.

Setup steps: [deployment guide](docs/deployment.md).

## Limitations

- **Draws are close to unpredictable here.** The production model never made a draw its top pick on the test seasons, and draw probabilities barely separate drawn matches from the rest.
- **No team news.** Injuries, suspensions, lineups, transfers and manager changes are not in the data. Bookmakers price them in.
- **Premier League matches only.** Cup and European fixtures are missing, so rest and fatigue are understated.
- **Little xG history.** It starts in 2024-25, and the xG model showed no measurable benefit on 2025-26.
- **Points deductions are not modelled**, so league-position features differ from the official table in affected seasons such as 2023-24.
- **2018-22 scores are slightly optimistic.** Those seasons also chose the hyperparameters. The 2024-26 test does not have this problem.
- **XGBoost results depend slightly on CPU threads.** The code uses 4; a machine with fewer may see log loss move by about 0.0002.
- **Restoring models needs unchanged source data.** It was verified on Windows and Linux with the pinned versions. If a source later corrects an old match, the check may fail, in which case nothing is saved.

This is a forecasting project, not betting advice.

## Future improvements

- Decide v1 against v2 when the 2026-27 season ends.
- Add team news and European fixtures, if a source with reliable pre-match timestamps can be found.
- Simplify the features: dropping the 55 form features looked slightly better, but not significantly, on the test.
- Revisit xG once several seasons exist.
- Test a clearly separate model that uses betting odds.
- Host the dashboard publicly on a small server.

## Data sources and further reading

Data: [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) (primary), [FPL Core Insights](https://github.com/olbauday/FPL-Core-Insights) (fixtures and advanced stats), and a [Kaggle dataset](https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025) used only to cross-check scores. See [data sources](docs/data_sources.md) for terms.

More detail: [features](docs/features.md), [models and evaluation](docs/models.md), [dashboard](docs/dashboard.md), [deployment](docs/deployment.md), [data dictionary](docs/data_dictionary.md), [audit](docs/audit.md).
