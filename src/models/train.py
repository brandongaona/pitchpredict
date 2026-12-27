"""Phase 3: tune, train and compare models. The test seasons are never used.

Core models (2011-12 .. 2021-22 training):
  dummy            class frequencies (the floor)
  logreg_elo_only  multinomial logistic regression on Elo only
  logreg           multinomial logistic regression, all core features
  xgboost          gradient-boosted trees, multi:softprob
  poisson          two Poisson goal models -> outcome probabilities

1. Tune hyperparameters by expanding-window CV inside the training seasons.
2. Refit each model on all training seasons with its best parameters.
3. Score once on the validation seasons (2022-23, 2023-24).

Enhanced model: core probabilities + advanced-stat adjustment, trained on
2024-25 (see src/models/enhanced.py), alpha chosen by gameweek-block CV.

Run:  python -m src.models.train
"""

from __future__ import annotations

import itertools
import json
import logging
import subprocess
from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.config import PROJECT_ROOT, load_config, project_path, setup_logging
from src.models.data import (
    CLASSES,
    core_feature_list,
    core_splits,
    data_timestamp,
    expanding_folds,
    load_model_table,
    seasons_between,
)
from src.models.enhanced import StackedEnhancedModel
from src.models.estimators import build_model
from src.models.metrics import evaluate, market_probabilities

logger = logging.getLogger(__name__)

ELO_ONLY_FEATURES = ["elo_diff"]
MODEL_NAMES = ["dummy", "logreg_elo_only", "logreg", "xgboost", "poisson"]


def param_grid(name: str) -> list[dict]:
    """All hyperparameter combinations for a model (one empty dict if none)."""
    grids = load_config()["models"]["grids"]
    grid = grids.get("logreg" if name == "logreg_elo_only" else name)
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def assert_no_test_rows(*frames: pd.DataFrame) -> None:
    """Guard: core training/tuning/validation must never see test seasons."""
    first_test = load_config()["models"]["core_split"]["test"][0]
    for frame in frames:
        if (frame["season_start_year"] >= first_test).any():
            raise RuntimeError("Test-season rows reached core training or validation")


def tune(name: str, df: pd.DataFrame, features: list[str]) -> tuple[dict, pd.DataFrame]:
    """Expanding-window CV over the grid; returns best params and all scores."""
    rows = []
    for params in param_grid(name):
        for season, train, valid in expanding_folds(df):
            assert_no_test_rows(train, valid)
            model = build_model(name, params).fit(train[features], train)
            scores = evaluate(valid["target"].to_numpy(), model.predict_proba(valid[features]))
            rows.append(
                {"model": name, "params": json.dumps(params), "fold_season": season, **scores}
            )
    cv = pd.DataFrame(rows)
    mean = cv.groupby("params")["log_loss"].mean()
    best = json.loads(mean.idxmin())
    logger.info("%-16s best %s  CV log loss %.4f", name, best, mean.min())
    return best, cv


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_artifact(folder: str, name: str, model: Any, metadata: dict) -> None:
    """Save the fitted model (joblib) and its metadata (JSON) side by side."""
    out = PROJECT_ROOT / "models" / folder
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, out / f"{name}.joblib")
    (out / f"{name}.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def _metadata(
    name: str, params: dict, features: list[str], train: pd.DataFrame, extra: dict
) -> dict:
    return {
        "model": name,
        "params": params,
        "features": features,
        "classes": CLASSES,
        "class_names": ["away_win", "draw", "home_win"],
        "train_seasons": sorted(train["season"].unique().tolist()),
        "training_cutoff_utc": str(train["cutoff_utc"].max()),
        "n_train": int(len(train)),
        "data_timestamp": data_timestamp(),
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "random_state": load_config()["models"]["random_state"],
        "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
        **extra,
    }


def train_core(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tune, fit and validate every core model."""
    splits = core_splits(table)
    train, valid = splits["train"], splits["validation"]
    assert_no_test_rows(train, valid)
    core_features = core_feature_list(table)
    logger.info(
        "Core: %d train rows, %d validation rows, %d features",
        len(train),
        len(valid),
        len(core_features),
    )

    results, cv_tables, best_params = [], [], {}
    predictions = valid[["match_id", "season", "target"]].copy()
    y_valid = valid["target"].to_numpy()
    for name in MODEL_NAMES:
        features = ELO_ONLY_FEATURES if name == "logreg_elo_only" else core_features
        params, cv = tune(name, train, features)
        best_params[name] = params
        cv_tables.append(cv)
        cv_best = cv[cv["params"] == json.dumps(params)]

        model = build_model(name, params).fit(train[features], train)
        proba = model.predict_proba(valid[features])
        scores = evaluate(y_valid, proba)
        results.append(
            {
                "model": name,
                "params": json.dumps(params),
                "cv_log_loss": cv_best["log_loss"].mean(),
                "cv_log_loss_std": cv_best["log_loss"].std(),
                **scores,
            }
        )
        predictions[[f"{name}_p_away", f"{name}_p_draw", f"{name}_p_home"]] = proba
        save_artifact(
            "core",
            name,
            model,
            _metadata(
                name,
                params,
                features,
                train,
                {"cv_log_loss": float(cv_best["log_loss"].mean()), "validation": scores},
            ),
        )

    # Market benchmark on the same matches (never a model input).
    market = market_probabilities(valid)
    ok = ~np.isnan(market).any(axis=1)
    market_cv = np.mean(
        [
            evaluate(v["target"].to_numpy(), market_probabilities(v)).get("log_loss")
            for _, _, v in expanding_folds(train)
        ]
    )
    results.append(
        {
            "model": "market_benchmark",
            "params": "{}",
            "cv_log_loss": market_cv,
            "cv_log_loss_std": np.nan,
            **evaluate(y_valid[ok], market[ok]),
        }
    )
    predictions[["market_p_away", "market_p_draw", "market_p_home"]] = market

    out = PROJECT_ROOT / "models" / "core"
    predictions.to_parquet(out / "validation_predictions.parquet", index=False)
    return pd.DataFrame(results), pd.concat(cv_tables, ignore_index=True), best_params


def gameweek_fold(season: pd.DataFrame, first: int, last: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate on gameweeks first..last, fit on matches played before them.

    Gameweek numbers alone are not chronological: a postponed GW15 match can be
    played in GW24, so the kickoff time must also precede the validation block.
    """
    val_rows = season[season["gameweek"].between(first, last)]
    fit_rows = season[
        (season["gameweek"] < first) & (season["cutoff_utc"] < val_rows["cutoff_utc"].min())
    ]
    return fit_rows, val_rows


def train_enhanced(table: pd.DataFrame, best_params: dict) -> pd.DataFrame:
    """Stacked enhanced model on 2024-25; alpha by gameweek-block CV.

    The core configuration is already frozen (chosen on training CV only)
    before this runs, so nothing here can influence core-model choices.
    """
    cfg = load_config()["models"]["enhanced"]
    core_features = core_feature_list(table)
    base_name = cfg["base_model"]
    base_rows = seasons_between(table, *cfg["base_train"])
    base = build_model(base_name, best_params[base_name]).fit(base_rows[core_features], base_rows)

    season = seasons_between(table, *cfg["train"])
    if season["gameweek"].isna().any():
        raise ValueError("Enhanced training rows need FPL gameweeks")
    features = cfg["features"]
    rows = []
    for alpha in cfg["alpha_grid"]:
        for first, last in cfg["cv_gameweek_blocks"]:
            fit_rows, val_rows = gameweek_fold(season, first, last)
            model = StackedEnhancedModel(base, features, alpha).fit(
                fit_rows[core_features], fit_rows
            )
            y = val_rows["target"].to_numpy()
            enhanced = evaluate(y, model.predict_proba(val_rows[core_features], val_rows))
            base_only = evaluate(y, base.predict_proba(val_rows[core_features]))
            rows.append(
                {
                    "alpha": alpha,
                    "block": f"GW{first}-{last}",
                    "n": enhanced["n"],
                    "enhanced_log_loss": enhanced["log_loss"],
                    "base_log_loss": base_only["log_loss"],
                }
            )
    cv = pd.DataFrame(rows)
    cv["delta"] = cv["enhanced_log_loss"] - cv["base_log_loss"]
    best_alpha = float(cv.groupby("alpha")["enhanced_log_loss"].mean().idxmin())
    final = StackedEnhancedModel(base, features, best_alpha).fit(season[core_features], season)
    save_artifact(
        "enhanced",
        "stacked_logreg",
        final,
        _metadata(
            "stacked_enhanced",
            {"alpha": best_alpha, "base_model": base_name, "base_params": best_params[base_name]},
            features,
            season,
            {
                "base_train_seasons": sorted(base_rows["season"].unique().tolist()),
                "core_features": core_features,
                "coefficients": {
                    "intercepts": final.logit_.b_.tolist(),
                    "weights": dict(zip(features, final.logit_.w_.T.tolist())),
                },
            },
        ),
    )
    logger.info(
        "Enhanced: best alpha %s, mean delta vs base %.4f",
        best_alpha,
        cv[cv["alpha"] == best_alpha]["delta"].mean(),
    )
    return cv


def write_report(results: pd.DataFrame, cv: pd.DataFrame, enhanced_cv: pd.DataFrame) -> None:
    out = project_path("reports") / "models"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "phase3_core_results.csv", index=False)
    cv.to_csv(out / "phase3_core_cv.csv", index=False)
    enhanced_cv.to_csv(out / "phase3_enhanced_cv.csv", index=False)

    cols = [
        "model",
        "params",
        "cv_log_loss",
        "log_loss",
        "brier",
        "rps",
        "accuracy",
        "macro_f1",
        "draw_predicted_rate",
    ]
    lines = [
        "# Phase 3 model comparison",
        "",
        "Generated by `python -m src.models.train`. Test seasons (2024-25, 2025-26) were "
        "**not** used.",
        "",
        "- `cv_log_loss`: mean over expanding-window folds validating on 2018-19..2021-22 "
        "(used to choose hyperparameters).",
        "- other columns: one-time score on the validation seasons 2022-23 and 2023-24 "
        f"(n = {int(results['n'].iloc[0])}).",
        "- `market_benchmark`: bookmaker-implied probabilities, for reference only.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for row in results[cols].itertuples(index=False):
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    summary = enhanced_cv.groupby("alpha")[["enhanced_log_loss", "base_log_loss", "delta"]].mean()
    lines += [
        "",
        "## Enhanced model (gameweek-block CV inside 2024-25)",
        "",
        "| alpha | enhanced log loss | core-base log loss | delta |",
        "|---|---|---|---|",
    ]
    for alpha, r in summary.iterrows():
        lines.append(
            f"| {alpha:g} | {r.enhanced_log_loss:.4f} | {r.base_log_loss:.4f} | {r.delta:+.4f} |"
        )
    lines += [
        "",
        f"Blocks: {sorted(enhanced_cv['block'].unique())}, "
        f"{int(enhanced_cv.groupby('alpha')['n'].sum().iloc[0])} matches in total. "
        "Small sample: differences of a few thousandths are within noise.",
    ]
    (out / "phase3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_logging()
    table = load_model_table()
    results, cv, best = train_core(table)
    enhanced_cv = train_enhanced(table, best)
    write_report(results, cv, enhanced_cv)
    pd.set_option("display.width", 200)
    print(
        results[
            [
                "model",
                "cv_log_loss",
                "log_loss",
                "brier",
                "rps",
                "accuracy",
                "macro_f1",
                "draw_predicted_rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
