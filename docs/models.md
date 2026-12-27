# Models (Phase 3)

`python -m src.models.train` tunes, trains and compares the models. Results are written to `reports/models/` (`phase3_summary.md` plus CSVs). Fitted models go to `models/core/*.joblib` and `models/enhanced/*.joblib`, each with a `.json` metadata file listing features, classes, parameters, training seasons, training cutoff, data timestamp, git commit, library versions and scores. `models/` is git-ignored; rerun the script to regenerate it.

## Data splits (season start years)

| | seasons | used for |
|---|---|---|
| burn-in | 2010-11 | history only: Elo and rolling features warm up |
| train | 2011-12 .. 2021-22 (4,180 matches) | fitting, and expanding-window CV for tuning |
| validation | 2022-23 .. 2023-24 (760 matches) | one honest score per model; calibration/ablations in Phase 4 |
| test | 2024-25 .. 2025-26 | **untouched**; final evaluation in Phase 4 only |

`assert_no_test_rows` stops the core training code if a test-season row ever reaches it.

**Expanding-window CV:** fold *s* trains on 2011-12 .. (*s*−1) and validates on season *s*, for *s* = 2018-19 .. 2021-22. The data is never shuffled, and every validation season is later than all of its training data, so the folds mimic real forecasting.

## Core models (114 features from every group except `advanced`)

| model | details | chosen by CV |
|---|---|---|
| `dummy` | predicts training class frequencies | — |
| `logreg_elo_only` | multinomial logistic regression on `elo_diff` | α = 100 |
| `logreg` | median imputation + missing indicators → standardize → multinomial logistic regression (L2) | α = 1000 (C = 0.001) |
| `xgboost` | `multi:softprob`, learning rate 0.03, subsample/colsample 0.8, min_child_weight 5; NaN handled natively | depth 1, 300 trees |
| `poisson` | two `PoissonRegressor`s (home and away goals) → outcome probabilities | α = 1.0 |

Notes:
- In scikit-learn 1.10, `C` is deprecated in favour of `alpha = 1/C`.
- Imputation and scaling sit **inside** each pipeline, so their statistics are learned from the training fold only.
- Probabilities are always reordered with the fitted model's `classes_` into [away_win, draw, home_win] (`proba_in_class_order`). The column order is never assumed.

**Poisson → outcome:** with independent goal counts $H\sim\text{Pois}(\lambda_H)$ and $A\sim\text{Pois}(\lambda_A)$:
- $P(\text{home}) = \sum_{i>j} P(H=i)P(A=j)$
- $P(\text{draw}) = \sum_i P(H=i)P(A=i)$

The sums are truncated at 10 goals and renormalized. λ is clipped to [0.05, 6]. Independence slightly under-predicts draws (Dixon–Coles adds a correction for this).

### Tuning notes
- In the first run every model chose the simplest edge of its grid. The grids were extended and the CV rerun, and the optima now sit inside the grids, except XGBoost at depth 1, the simplest tree possible.
- Depth-1 trees (stumps) form an additive model with no feature interactions. Together with `logreg_elo_only` doing as well as everything else, this says **most of the signal is team strength, and adding features mostly adds noise**. Phase 4 ablations will quantify this.
- Rest days had to be capped at 21 (Phase 2 feature). Uncapped, Cardiff's return in 2018 after 1,553 days was a 120-standard-deviation outlier that made the Poisson model predict 657,000 goals.

## Enhanced model (stacked)

There are only 2.4 seasons of xG, which is too little to learn everything from scratch. The enhanced model therefore **adjusts the core model's probabilities**:

$$\text{logit}_k = \log p^{\text{core}}_k + b_k + w_k^\top z, \qquad \text{loss} = \text{NLL} + \tfrac{\alpha}{2}\lVert W\rVert^2$$

- **Offset:** the core log-probabilities enter as a fixed, unpenalized offset (`OffsetMultinomialLogit`, fitted with L-BFGS and an analytic gradient, which is checked numerically in the tests). As α→∞ the model reduces to the core model with re-fitted intercepts.
- **Base model:** the core `logreg`, refit on 2011-12 .. 2023-24, so its 2024-25 probabilities are out-of-sample.
- **Training:** 2024-25. α is chosen by expanding gameweek-block CV inside that season (GW20-25, 26-31, 32-38).
- **Advanced features:** `xg_diff`, the xG attack-vs-defence proxies, `possession_diff`, and finishing over-performance. They are standardized, and missing values become 0, meaning "no adjustment".
- **Comparison:** the enhanced model is compared with core on identical 2025-26 matches in Phase 4. 2024-25 is part of the core test set, but the core configuration was frozen before the enhanced model was fitted, so nothing learned here can influence core choices.

## Phase 3 results

These numbers are reproduced by the script. They are **validation-season scores, not test scores.**

| model | CV log loss (± sd over folds) | validation log loss | validation accuracy |
|---|---|---|---|
| dummy | 1.0671 ± 0.018 | 1.0523 | 0.472 |
| logreg_elo_only | 0.9692 ± 0.050 | 0.9535 | 0.558 |
| logreg | 0.9739 ± 0.044 | 0.9530 | 0.567 |
| xgboost | 0.9696 ± 0.046 | 0.9554 | 0.561 |
| poisson | 0.9699 ± 0.048 | 0.9502 | 0.574 |
| market (benchmark) | 0.9516 | 0.9375 | 0.574 |

How to read this:
- **Every model beats the dummy by about 0.10 log loss.** That's real signal.
- **The four real models are within 0.005 of each other.** The standard error of a 760-match mean log loss is about 0.011, so their order is not reliable yet. Phase 4 will use paired comparisons on identical matches.
- **All of them trail the bookmakers by 0.013-0.018**, which is expected for a model that doesn't use team news or market information.
- **No model ever predicts a draw as the most likely outcome**, so draw recall is about 0. That's normal: draws are rarely the single most likely result. Log loss still rewards good draw *probabilities*.
- **Enhanced:** the best α is 100, with log loss 0.0025 better than the base model over 190 matches. Most of that gain comes from the intercepts (2024-25 had unusually weak home advantage), not from xG. The xG adjustment adds less than 0.001, well within noise. **There's no evidence yet that xG helps.**

# Phase 4: evaluation

## Stage A: out-of-sample evaluation (`python -m src.models.evaluate`)

Each season from 2018-19 to 2023-24 is predicted by models trained only on earlier seasons, with the hyperparameters locked in Phase 3. That gives 2,280 out-of-sample matches per model. The full report is `reports/models/phase4_evaluation.md`, with figures in `reports/models/figures/`.

| model | log loss | Brier | RPS | accuracy |
|---|---|---|---|---|
| market (benchmark) | 0.9469 | 0.5591 | 0.1949 | 0.560 |
| **ensemble** (mean of logreg, xgboost, poisson) | **0.9623** | 0.5695 | 0.1996 | 0.554 |
| poisson | 0.9632 | 0.5704 | 0.2002 | 0.551 |
| logreg_elo_only | 0.9640 | 0.5708 | 0.2001 | 0.552 |
| xgboost | 0.9654 | 0.5712 | 0.2001 | 0.548 |
| logreg | 0.9666 | 0.5716 | 0.2002 | 0.551 |
| dummy | 1.0621 | 0.6426 | 0.2351 | 0.447 |

**Paired bootstrap against the ensemble** (95% CI of the mean per-match log-loss difference; pairing removes match difficulty, so it detects small gaps):

| model | difference vs ensemble | 95% CI | verdict |
|---|---|---|---|
| poisson | +0.0009 | [−0.0016, 0.0034] | indistinguishable |
| logreg_elo_only | +0.0017 | [−0.0034, 0.0065] | indistinguishable |
| xgboost | +0.0031 | [−0.0007, 0.0069] | borderline |
| logreg | +0.0043 | [0.0015, 0.0074] | ensemble is better |
| market | −0.0154 | [−0.0216, −0.0093] | market is better |

**Calibration:**
- The models are already well calibrated. In each confidence bin, mean confidence is within about 2 points of accuracy.
- Vector scaling fitted on 2018-2021 *hurt* 2022-2023 log loss by about 0.005 for every model. It learned "fewer home wins" from 2020-21, the empty-stadium season, and home advantage came back afterwards.
- So no calibration is applied. A static calibrator can't follow regime changes; the models' `no_crowd` feature can.

**Draws:** the models' mean draw probability is 0.235, against an actual draw rate of 0.221. They separate draws only weakly: the average draw probability is 0.244 for matches that were drawn and 0.232 for those that weren't. The market is only slightly better, at 0.252 vs 0.235. Draws are close to unpredictable from these data.

**Ablations** (multinomial logreg, α re-tuned by CV for each configuration):
- **Elo** carries most of the signal. Removing it costs about +0.006 in CV log loss.
- **Shot-based attack/defence features** add a little: removing them gives +0.001 in CV and +0.008 in 2022-23.
- **Venue, head-to-head, standings and context** each change log loss by ≤0.002 in either direction.
- **The 55 form features hurt.** Removing them improves CV (0.9712 vs 0.9739) and 2022-23 (0.9486 vs 0.9520), because they mostly repeat what Elo already captures.
- This finding was made *after* seeing these seasons, so "core minus form" is evaluated on the test set only as a labelled **exploratory** model.

## Pre-registered test protocol (`reports/models/test_protocol.json`)

These rules were written before the test set was touched:
- **Primary model:** the ensemble, as the lowest pooled out-of-sample log loss among the candidates.
- **No calibration:** the calibrator didn't clear the +0.002 improvement threshold.
- **Training:** refit on 2011-12 .. 2023-24 with the locked hyperparameters, then score 2024-25 and 2025-26 once.
- **Reporting:** every model and the market are reported. The headline is the ensemble's log loss.
- **Enhanced vs core:** compared on identical 2025-26 matches, against both the core models trained through 2023-24 and the core models refit through 2024-25. The refit versions see 2024-25 just as the enhanced model does.

## Stage B: the test run (`python -m src.models.test_eval --confirm`)

Run once, only after the owner approves. It refuses to run without `--confirm`, refuses to run a second time without `--allow-rerun` (any rerun is recorded), and stops if the model parameters differ from the protocol.

**Executed once on 2026-12-18 (UTC), as pre-registered. Nothing was changed after seeing the results.** Raw outputs: `reports/models/test_results.json` and `reports/models/test_*.csv`.

### Test results (2024-25 and 2025-26, 760 matches)

| model | log loss | Brier | RPS | accuracy |
|---|---|---|---|---|
| market (benchmark) | 0.9929 | 0.5945 | 0.2013 | 0.518 |
| poisson | 1.0054 | 0.6024 | 0.2052 | 0.503 |
| *logreg_core_minus_form_goals (exploratory)* | *1.0091* | *0.6053* | *0.2062* | *0.495* |
| logreg_elo_only | 1.0097 | 0.6064 | 0.2070 | 0.496 |
| **ensemble (pre-registered headline)** | **1.0114** | 0.6062 | 0.2062 | 0.505 |
| logreg | 1.0116 | 0.6069 | 0.2067 | 0.505 |
| xgboost | 1.0245 | 0.6136 | 0.2084 | 0.492 |
| dummy | 1.0823 | 0.6558 | 0.2316 | 0.417 |

**Headline: the ensemble scores a log loss of 1.0114 on the test seasons.** That is 0.071 better than the dummy and 0.019 worse than the bookmakers.

Paired bootstrap against the ensemble (negative = model better):

| model | difference | 95% CI |
|---|---|---|
| market | −0.0185 | [−0.0279, −0.0093] |
| poisson | −0.0061 | [−0.0103, −0.0019] |
| core minus form (exploratory) | −0.0023 | [−0.0059, 0.0014] |
| logreg_elo_only | −0.0018 | [−0.0093, 0.0059] |
| logreg | +0.0001 | [−0.0036, 0.0040] |
| xgboost | +0.0131 | [0.0069, 0.0192] |

### What the test shows
- **The test seasons are harder for everyone.** Compared with 2018-2024 out-of-sample, every model gets worse by about 0.045, and so does the market (+0.046). Home wins fell to 40.8% and 42.6%, and 2025-26 has 27.4% draws, the most in the dataset's recent seasons. The models' *gap to the market* hardly changed (0.015 → 0.019).
- **Poisson beat the pre-registered ensemble**, with a confidence interval excluding zero. It was also the best single model before the test (0.9632, against 0.9623 for the ensemble), but this remains a test-set finding. The headline stays the ensemble; switching now would be choosing on the test set.
- **XGBoost degraded most** (+0.059), consistent with tree models fitting the past regime more tightly.
- **Calibration got worse.** The models are mildly overconfident on the test seasons (45% confidence → 39% accuracy; 65% → 59%), and they under-predict draws (mean draw probability 23.2% against 25.9% actual). Draw-class ECE is 0.060. A perfectly calibrated model would average 0.039 on this many matches, and only 2% of simulations reach 0.060 (`python -m src.models.calibration`, [audit](audit.md)). Raw ECE values from samples of different sizes should not be compared directly.
- **Dropping the form features** (exploratory) points in the same direction as the ablation, but the difference is not significant.
- **Enhanced (xG) vs core on 2025-26 (380 matches):** enhanced 1.0389 vs ensemble 1.0357 (+0.0031, CI [−0.011, 0.018]) and vs its own base logreg +0.0013 (CI [−0.013, 0.016]). **No evidence that the xG adjustment helps.**

# Phase 5: prediction engine and the 2026-27 forward test

## Production model

**`poisson_v1`** is the Phase 3 Poisson model: the same 114 features and α = 1.0, refit on every completed season from 2011-12 to 2025-26 (5,700 matches).
- The 2024-26 test seasons are now ordinary training and tuning data, by owner decision, because their one-time evaluation has run.
- Why Poisson: it had the best single-model score before the test, it was significantly better than the ensemble on the test, and it predicts **scorelines**, not just outcomes.
- The test results informed this choice, so the reported Phase 4 headline stays the pre-registered ensemble (1.011). The forward test below gives the choice a clean check.

## The v2 challenger: Dixon-Coles plus time decay

- **Dixon-Coles** multiplies the four low scores by τ:
  - τ(0,0) = 1 − λμρ, τ(0,1) = 1 + λρ, τ(1,0) = 1 + μρ, τ(1,1) = 1 − ρ
  - ρ < 0 moves probability from 1-0 and 0-1 to 0-0 and 1-1
  - ρ is fitted by maximum likelihood after the two goal regressions. Only τ depends on ρ, so the fit is a one-dimensional optimisation.
- **Time decay** weights a training match played *d* days before the newest one by 0.5^(d/h), where h is the half-life.
- **Tuning** used expanding-window CV on 2018-19 .. 2025-26 (`reports/forward/v2_tuning.csv`). The Phase 4 test seasons are included because their one-time evaluation has already run, and the drift time decay targets happened in them. 2026-27 is never a tuning season.

| half-life | Poisson CV log loss | with Dixon-Coles | 2024-25 / 2025-26, with Dixon-Coles |
|---|---|---|---|
| 1 year | 0.9785 | 0.9794 | 0.9896 / 1.0342 |
| 2 years | 0.9754 | 0.9760 | 0.9835 / 1.0313 |
| 4 years | 0.9741 | 0.9745 | 0.9808 / 1.0297 |
| 8 years | 0.9738 | 0.9742 | 0.9803 / 1.0291 |
| none | 0.9737 | 0.9741 | 0.9804 / 1.0286 |

  - **Time decay does not help, even in the drift seasons.** "None" wins (tied with 8 years to 0.0001). Elo and the rolling features already weight recent matches, so down-weighting old training rows adds nothing.
  - **Dixon-Coles hurts on average (+0.0004) but helps in 2024-25 and 2025-26** (−0.0006 and −0.0012), the high-draw seasons. ρ ≈ −0.04 is in the usual published range.
  - The registered `poisson_v2` is therefore v1 plus Dixon-Coles (ρ = −0.0365). The forward test asks whether the draw correction pays off in 2026-27.
  - The first registration tuned on 2018-2023 only and selected the same model. It was replaced by owner decision before any 2026-27 match was scored, and this is recorded in the protocol's `registration_history`. The frozen model files are byte-identical.

## Forward test (`reports/forward/forward_protocol.json`)

This was registered before any 2026-27 match was scored:
- **Matches:** every completed 2026-27 match.
- **Primary comparison:** v2 against v1, using the paired bootstrap of per-match log loss.
- **Decision rule:** at season end, v2 replaces v1 only if the 95% CI lies entirely below 0.
- **Interim looks** are allowed but change nothing.
- **Integrity:** each model file's sha256 is recorded and checked on every load; a tampered file stops everything. A prediction fingerprint on 2025-26 detects changes to past features (for example, a source correcting old data).

## Commands

```
python -m src.data.pipeline                  # refresh data, then
python -m src.features.build                 # rebuild features (never at the same time)
python -m src.predict.production --restore   # new machine: rebuild the frozen models
python -m src.predict.predict                # predict each team's next fixture
python -m src.predict.forward_eval --dry-run # integrity checks only
python -m src.predict.forward_eval           # interim/final forward-test report
python -m src.predict.production             # freeze + register (once; --force to redo)
```

**The engine predicts only each team's next fixture.** A later fixture's Elo, form, rest-day and congestion features would ignore the match in between. Every new forecast is written once to `reports/predictions/records/`, an audit trail showing it existed before kickoff (format: [deployment guide](deployment.md#forecast-records)). `prediction_log.csv` holds the forecasts made before that format and is no longer written.
