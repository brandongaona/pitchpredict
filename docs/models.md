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
- **Enhanced:** the best α is 100, with log loss 0.0017 better than the base model over 190 matches. Most of that gain comes from the intercepts (2024-25 had unusually weak home advantage), not from xG. The xG adjustment adds at most about 0.001, well within noise. **There's no evidence yet that xG helps.**
