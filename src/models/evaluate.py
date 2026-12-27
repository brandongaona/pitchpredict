"""Phase 4 (stage A): evaluation on out-of-sample predictions, test set untouched.

Every season 2018-19 .. 2023-24 is predicted by models trained only on the
seasons before it (expanding window, hyperparameters locked from Phase 3).
Those 2,280 out-of-sample predictions are used for:

  * paired model comparisons with bootstrap confidence intervals
  * calibration (fit on 2018-2021, judged on 2022-2023)
  * breakdowns by season, by confidence and on draws
  * feature-group ablations

and finally a pre-registered test protocol (reports/models/test_protocol.json)
is written. The test seasons are never touched here.

Run:  python -m src.models.evaluate
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import PROJECT_ROOT, load_config, project_path, setup_logging  # noqa: E402
from src.features.feature_sets import CORE_GROUPS, select_features  # noqa: E402
from src.models.calibration import (  # noqa: E402
    VectorScaling,
    expected_calibration_error,
    paired_bootstrap,
    per_match_log_loss,
    reliability_table,
)
from src.models.data import CLASS_NAMES, core_feature_list, load_model_table, seasons_between  # noqa: E402
from src.models.estimators import build_model  # noqa: E402
from src.models.metrics import evaluate, market_probabilities  # noqa: E402
from src.models.train import assert_no_test_rows, param_grid  # noqa: E402

logger = logging.getLogger(__name__)

MODELS = ["dummy", "logreg_elo_only", "logreg", "xgboost", "poisson"]
ENSEMBLE_MEMBERS = ["logreg", "xgboost", "poisson"]
CANDIDATES = ["logreg_elo_only", "logreg", "xgboost", "poisson", "ensemble"]
OOS_SEASONS = [2018, 2019, 2020, 2021, 2022, 2023]
CALIBRATION_FIT_SEASONS = [2018, 2019, 2020, 2021]
CALIBRATION_EVAL_SEASONS = [2022, 2023]
CALIBRATION_MIN_GAIN = 0.002  # apply calibration on test only if it helps this much
PCOLS = ["p_away", "p_draw", "p_home"]


def locked_params() -> dict[str, dict]:
    """Hyperparameters and features chosen in Phase 3 (from model metadata)."""
    out = {}
    for name in MODELS:
        meta = json.loads((PROJECT_ROOT / "models" / "core" / f"{name}.json").read_text())
        out[name] = {"params": meta["params"], "features": meta["features"]}
    return out


def out_of_sample_predictions(table: pd.DataFrame, locked: dict) -> pd.DataFrame:
    """Long table: one row per (model, match) with out-of-sample probabilities."""
    first_train = load_config()["models"]["core_split"]["train"][0]
    frames = []
    for season in OOS_SEASONS:
        train = seasons_between(table, first_train, season - 1)
        test = table[table["season_start_year"] == season]
        assert_no_test_rows(train, test)
        base = test[["match_id", "season", "season_start_year", "target"]]
        for name in MODELS:
            feats = locked[name]["features"]
            model = build_model(name, locked[name]["params"]).fit(train[feats], train)
            frames.append(
                base.assign(model=name).join(
                    pd.DataFrame(model.predict_proba(test[feats]), columns=PCOLS, index=test.index)
                )
            )
        frames.append(
            base.assign(model="market").join(
                pd.DataFrame(market_probabilities(test), columns=PCOLS, index=test.index)
            )
        )
        logger.info("Out-of-sample predictions for %d-%d done", season, season + 1)
    long = pd.concat(frames, ignore_index=True)
    members = long[long["model"].isin(ENSEMBLE_MEMBERS)]
    ensemble = (
        members.groupby("match_id", sort=False)
        .agg(
            {
                "season": "first",
                "season_start_year": "first",
                "target": "first",
                **{c: "mean" for c in PCOLS},
            }
        )
        .reset_index()
        .assign(model="ensemble")
    )
    return pd.concat([long, ensemble], ignore_index=True)


def _proba(df: pd.DataFrame) -> np.ndarray:
    return df[PCOLS].to_numpy()


def metrics_table(preds: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in preds.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **evaluate(group["target"].to_numpy(), _proba(group))})
    return pd.DataFrame(rows)


def paired_comparisons(preds: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Each model vs ``reference`` on identical matches (negative = model better)."""
    wide = {m: g.set_index("match_id").sort_index() for m, g in preds.groupby("model")}
    ref = wide[reference]
    ref_loss = per_match_log_loss(_proba(ref), ref["target"].to_numpy())
    rows = []
    for model, frame in wide.items():
        if model == reference:
            continue
        frame = frame.loc[ref.index]
        loss = per_match_log_loss(_proba(frame), frame["target"].to_numpy())
        rows.append({"model": model, "vs": reference, **paired_bootstrap(loss, ref_loss)})
    return pd.DataFrame(rows).sort_values("mean_diff")


def calibration_study(preds: pd.DataFrame) -> pd.DataFrame:
    """Fit vector scaling on 2018-2021 predictions, judge it on 2022-2023."""
    rows = []
    for model in CANDIDATES:
        p = preds[preds["model"] == model]
        fit = p[p["season_start_year"].isin(CALIBRATION_FIT_SEASONS)]
        held = p[p["season_start_year"].isin(CALIBRATION_EVAL_SEASONS)]
        cal = VectorScaling().fit(_proba(fit), fit["target"].to_numpy())
        y = held["target"].to_numpy()
        raw, calibrated = evaluate(y, _proba(held)), evaluate(y, cal.transform(_proba(held)))
        rows.append(
            {
                "model": model,
                "a": cal.a_,
                "b_draw": cal.b_[1],
                "b_home": cal.b_[2],
                "raw_log_loss": raw["log_loss"],
                "calibrated_log_loss": calibrated["log_loss"],
                "gain": raw["log_loss"] - calibrated["log_loss"],
                **{
                    f"ece_raw_{k}": v
                    for k, v in expected_calibration_error(_proba(held), y).items()
                },
                **{
                    f"ece_cal_{k}": v
                    for k, v in expected_calibration_error(cal.transform(_proba(held)), y).items()
                },
            }
        )
    return pd.DataFrame(rows)


def confidence_table(preds: pd.DataFrame, model: str) -> pd.DataFrame:
    p = preds[preds["model"] == model]
    proba = _proba(p)
    conf = proba.max(axis=1)
    bins = pd.cut(conf, [0, 0.4, 0.5, 0.6, 0.7, 1.0])
    frame = pd.DataFrame(
        {"confidence": conf, "correct": proba.argmax(1) == p["target"].to_numpy(), "bin": bins}
    )
    return (
        frame.groupby("bin", observed=True)
        .agg(
            n=("correct", "size"),
            mean_confidence=("confidence", "mean"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
        .astype({"bin": str})
    )


def draw_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, p in preds.groupby("model"):
        y = p["target"].to_numpy()
        draws = y == 1
        rows.append(
            {
                "model": model,
                "actual_draw_rate": float(draws.mean()),
                "mean_p_draw": float(p["p_draw"].mean()),
                "max_p_draw": float(p["p_draw"].max()),
                "p_draw_when_draw": float(p.loc[draws, "p_draw"].mean()),
                "p_draw_when_not_draw": float(p.loc[~draws, "p_draw"].mean()),
                "log_loss_on_draws": float(per_match_log_loss(_proba(p)[draws], y[draws]).mean()),
                "draw_predicted_rate": float((_proba(p).argmax(1) == 1).mean()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------- ablation -- #
ABLATION_STEPS = ["form_goals", "elo", "venue", "h2h", "attack_defence", "standings", "context"]


def _cv_logloss_logreg(table: pd.DataFrame, features: list[str]) -> tuple[float, float, float]:
    """Tune alpha by CV on 2018-2021 folds, then score 2022-2023 (expanding)."""
    first = load_config()["models"]["core_split"]["train"][0]

    def score(seasons, alpha):
        losses = []
        for s in seasons:
            tr = seasons_between(table, first, s - 1)
            te = table[table["season_start_year"] == s]
            m = build_model("logreg", {"alpha": alpha}).fit(tr[features], tr)
            losses.append(
                evaluate(te["target"].to_numpy(), m.predict_proba(te[features]))["log_loss"]
            )
        return float(np.mean(losses))

    grid = [p["alpha"] for p in param_grid("logreg")]
    cv = {a: score(CALIBRATION_FIT_SEASONS, a) for a in grid}
    best = min(cv, key=cv.get)
    return best, cv[best], score(CALIBRATION_EVAL_SEASONS, best)


def ablations(table: pd.DataFrame) -> pd.DataFrame:
    """Cumulative additions and leave-one-group-out, multinomial logreg."""
    core = core_feature_list(table)
    rows = []
    for i in range(len(ABLATION_STEPS)):
        groups = ABLATION_STEPS[: i + 1]
        feats = [c for c in select_features(core, groups)]
        alpha, cv, val = _cv_logloss_logreg(table, feats)
        rows.append(
            {
                "experiment": "cumulative",
                "groups": "+".join(groups),
                "added_or_removed": ABLATION_STEPS[i],
                "n_features": len(feats),
                "alpha": alpha,
                "cv_log_loss": cv,
                "val_log_loss": val,
            }
        )
        logger.info("ablation cumulative %-60s cv %.4f val %.4f", "+".join(groups), cv, val)
    for group in CORE_GROUPS:
        feats = select_features(core, [g for g in CORE_GROUPS if g != group])
        alpha, cv, val = _cv_logloss_logreg(table, feats)
        rows.append(
            {
                "experiment": "leave_one_out",
                "groups": f"core - {group}",
                "added_or_removed": group,
                "n_features": len(feats),
                "alpha": alpha,
                "cv_log_loss": cv,
                "val_log_loss": val,
            }
        )
        logger.info("ablation drop %-15s cv %.4f val %.4f", group, cv, val)
    for name, feats in [
        ("elo only", ["elo_diff"]),
        ("elo + form_goals", select_features(core, ["elo", "form_goals"])),
    ]:
        alpha, cv, val = _cv_logloss_logreg(table, feats)
        rows.append(
            {
                "experiment": "reference",
                "groups": name,
                "added_or_removed": "",
                "n_features": len(feats),
                "alpha": alpha,
                "cv_log_loss": cv,
                "val_log_loss": val,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures -- #
def plot_reliability(preds: pd.DataFrame, models: list[str], path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, name in zip(axes, CLASS_NAMES):
        ax.plot([0, 0.9], [0, 0.9], color="grey", lw=1, ls="--", label="perfect")
        for model in models:
            p = preds[preds["model"] == model]
            t = reliability_table(_proba(p), p["target"].to_numpy())
            t = t[t["outcome"] == name]
            ax.plot(t["mean_predicted"], t["observed"], marker="o", label=model)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("predicted probability")
    axes[0].set_ylabel("observed frequency")
    axes[0].legend()
    fig.suptitle("Reliability on out-of-sample seasons 2018-19 .. 2023-24")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_by_season(season_table: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for model, g in season_table.groupby("model"):
        if model == "dummy":
            continue
        ax.plot(
            g["season"],
            g["log_loss"],
            marker="o",
            label=model,
            ls="--" if model == "market" else "-",
        )
    ax.set_ylabel("log loss (lower is better)")
    ax.set_title("Out-of-sample log loss by season")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_ablation(abl: pd.DataFrame, path) -> None:
    cum = abl[abl["experiment"] == "cumulative"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(cum["added_or_removed"], cum["cv_log_loss"], marker="o", label="CV 2018-2021")
    ax.plot(cum["added_or_removed"], cum["val_log_loss"], marker="o", label="2022-2023")
    ax.set_xlabel("feature group added (cumulative)")
    ax.set_ylabel("log loss")
    ax.set_title("Feature-group ablation (multinomial logistic regression)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------- protocol -- #
def build_protocol(overall: pd.DataFrame, calib: pd.DataFrame, locked: dict) -> dict:
    """Pre-registered decisions for the single test evaluation."""
    cand = overall[overall["model"].isin(CANDIDATES)].sort_values("log_loss")
    primary = cand["model"].iloc[0]
    gain = float(calib.set_index("model").loc[primary, "gain"])
    cfg = load_config()["models"]
    return {
        "written_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "awaiting owner confirmation",
        "primary_model": primary,
        "selection_rule": "lowest mean log loss on pooled out-of-sample seasons 2018-19..2023-24 "
        f"among {CANDIDATES}",
        "apply_calibration": gain > CALIBRATION_MIN_GAIN,
        "calibration_rule": f"vector scaling, applied only if it improved 2022-2023 log loss by "
        f"> {CALIBRATION_MIN_GAIN} (observed gain {gain:+.4f}); refit on pooled "
        "out-of-sample predictions 2018-2023",
        "final_training_seasons": [
            cfg["core_split"]["train"][0],
            cfg["core_split"]["validation"][1],
        ],
        "test_seasons": cfg["core_split"]["test"],
        "locked_hyperparameters": {m: locked[m]["params"] for m in MODELS},
        "ensemble_members": ENSEMBLE_MEMBERS,
        "report_all_models": True,
        "exploratory_models": {
            "logreg_core_minus_form_goals": {
                "params": {"alpha": 1000},
                "groups": [g for g in CORE_GROUPS if g != "form_goals"],
                "note": "suggested by the Phase 4 ablation (chosen after seeing 2018-2023), so it "
                "is reported separately and can never be the headline result",
            }
        },
        "enhanced_comparison": {
            "matches": "2025-26 season",
            "enhanced": "stacked model from Phase 3 (base trained 2011-2023, adjusted on 2024-25)",
            "compared_against": [
                "primary model trained 2011-2023",
                "primary model refit 2011-2024 (sees 2024-25 like enhanced does)",
            ],
        },
        "headline_metric": "log loss of the primary model on all test matches",
    }


def write_protocol(protocol: dict, path: Path, results_path: Path) -> dict:
    """Write the protocol, unless the test has run: then it is a historical record."""
    if results_path.exists():
        logger.info("Test already evaluated: keeping the executed %s", path.name)
        return json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return protocol


def write_report(out, overall, seasons, comparisons, calib, conf, draws, abl, protocol) -> None:
    def table(df: pd.DataFrame, cols: list[str]) -> list[str]:
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for row in df[cols].itertuples(index=False):
            lines.append(
                "| "
                + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row)
                + " |"
            )
        return lines

    lines = [
        "# Phase 4 evaluation (out-of-sample, test set untouched)",
        "",
        "Generated by `python -m src.models.evaluate`. Each season 2018-19..2023-24 is "
        "predicted by models trained only on earlier seasons (hyperparameters from Phase 3). "
        f"n = {int(overall['n'].iloc[0])} matches per model.",
        "",
        "## Overall",
        "",
    ]
    lines += table(
        overall.sort_values("log_loss"),
        ["model", "log_loss", "brier", "rps", "accuracy", "macro_f1"],
    )
    lines += [
        "",
        f"## Paired comparison vs `{comparisons['vs'].iloc[0]}` "
        "(bootstrap 95% CI of mean log-loss difference; negative = model better)",
        "",
    ]
    lines += table(comparisons, ["model", "mean_diff", "ci_low", "ci_high", "p_a_better"])
    lines += ["", "## Calibration (vector scaling fit on 2018-2021, judged on 2022-2023)", ""]
    lines += table(
        calib,
        [
            "model",
            "a",
            "b_draw",
            "b_home",
            "raw_log_loss",
            "calibrated_log_loss",
            "gain",
            "ece_raw_draw",
            "ece_raw_home_win",
        ],
    )
    lines += ["", f"## Confidence bins (`{protocol['primary_model']}`)", ""]
    lines += table(conf, ["bin", "n", "mean_confidence", "accuracy"])
    lines += ["", "## Draws", ""]
    lines += table(
        draws,
        [
            "model",
            "actual_draw_rate",
            "mean_p_draw",
            "max_p_draw",
            "p_draw_when_draw",
            "p_draw_when_not_draw",
            "draw_predicted_rate",
        ],
    )
    lines += ["", "## By season (log loss)", ""]
    pivot = seasons.pivot(index="season", columns="model", values="log_loss").reset_index()
    lines += table(pivot, list(pivot.columns))
    lines += ["", "## Feature-group ablation (multinomial logreg, alpha re-tuned each time)", ""]
    lines += table(
        abl, ["experiment", "groups", "n_features", "alpha", "cv_log_loss", "val_log_loss"]
    )
    lines += [
        "",
        "## Pre-registered test protocol",
        "",
        "```json",
        json.dumps(protocol, indent=2),
        "```",
        "",
        "Figures: `reports/models/figures/`.",
    ]
    (out / "phase4_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_logging()
    table = load_model_table()
    locked = locked_params()
    preds = out_of_sample_predictions(table, locked)

    out = project_path("reports") / "models"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "models" / "evaluation").mkdir(parents=True, exist_ok=True)
    preds.to_parquet(
        PROJECT_ROOT / "models" / "evaluation" / "oos_predictions.parquet", index=False
    )

    overall = metrics_table(preds, ["model"])
    seasons = metrics_table(preds, ["model", "season"])
    reference = overall[overall["model"].isin(CANDIDATES)].sort_values("log_loss")["model"].iloc[0]
    comparisons = paired_comparisons(preds, reference)
    calib = calibration_study(preds)
    conf = confidence_table(preds, reference)
    draws = draw_table(preds)
    abl = ablations(table)
    protocol = build_protocol(overall, calib, locked)

    for name, df in [
        ("overall", overall),
        ("by_season", seasons),
        ("paired", comparisons),
        ("calibration", calib),
        ("confidence", conf),
        ("draws", draws),
        ("ablation", abl),
    ]:
        df.to_csv(out / f"phase4_{name}.csv", index=False)
    rel = pd.concat(
        [
            reliability_table(_proba(g), g["target"].to_numpy()).assign(model=m)
            for m, g in preds.groupby("model")
        ]
    )
    rel.to_csv(out / "phase4_reliability.csv", index=False)
    plot_reliability(preds, [reference, "market", "logreg_elo_only"], figs / "reliability.png")
    plot_by_season(seasons, figs / "log_loss_by_season.png")
    plot_ablation(abl, figs / "ablation.png")
    protocol = write_protocol(protocol, out / "test_protocol.json", out / "test_results.json")
    write_report(out, overall, seasons, comparisons, calib, conf, draws, abl, protocol)

    pd.set_option("display.width", 220)
    print(
        overall.sort_values("log_loss")[["model", "log_loss", "brier", "rps", "accuracy"]]
        .round(4)
        .to_string(index=False)
    )
    print(comparisons.round(4).to_string(index=False))
    print(
        calib[["model", "a", "b_draw", "b_home", "raw_log_loss", "calibrated_log_loss", "gain"]]
        .round(4)
        .to_string(index=False)
    )
    print(
        abl[["experiment", "groups", "n_features", "alpha", "cv_log_loss", "val_log_loss"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
