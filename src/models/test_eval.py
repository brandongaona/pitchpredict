"""Phase 4 (stage B): the single, pre-registered evaluation on the test seasons.

Follows reports/models/test_protocol.json exactly: models are refit with
their locked hyperparameters on 2011-12 .. 2023-24 and scored once on
2024-25 and 2025-26. Nothing here may be tuned in response to the results.

Refuses to run without --confirm, and refuses to run a second time
(the test set is only "unseen" once) unless --allow-rerun is given, in which
case the rerun is recorded in the results.

Run:  python -m src.models.test_eval --confirm
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

import joblib
import pandas as pd

from src.config import PROJECT_ROOT, project_path, setup_logging
from src.features.feature_sets import select_features
from src.models.calibration import (
    expected_calibration_error,
    paired_bootstrap,
    per_match_log_loss,
)
from src.models.data import core_feature_list, load_model_table, seasons_between
from src.models.estimators import build_model
from src.models.evaluate import (
    ENSEMBLE_MEMBERS,
    MODELS,
    PCOLS,
    confidence_table,
    draw_table,
    locked_params,
    metrics_table,
)
from src.models.metrics import market_probabilities

logger = logging.getLogger(__name__)

REPORTS = project_path("reports") / "models"
PROTOCOL_PATH = REPORTS / "test_protocol.json"
RESULTS_PATH = REPORTS / "test_results.json"


def _predict(
    model_name: str,
    params: dict,
    features: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    model = build_model(model_name, params).fit(train[features], train)
    return (
        test[["match_id", "season", "season_start_year", "target"]]
        .assign(model=label)
        .join(pd.DataFrame(model.predict_proba(test[features]), columns=PCOLS, index=test.index))
    )


def _ensemble(preds: pd.DataFrame, members: list[str], label: str) -> pd.DataFrame:
    sub = preds[preds["model"].isin(members)]
    return (
        sub.groupby("match_id", sort=False)
        .agg(
            {
                "season": "first",
                "season_start_year": "first",
                "target": "first",
                **{c: "mean" for c in PCOLS},
            }
        )
        .reset_index()
        .assign(model=label)
    )


def _paired(preds: pd.DataFrame, a: str, b: str) -> dict:
    pa = preds[preds["model"] == a].set_index("match_id").sort_index()
    pb = preds[preds["model"] == b].set_index("match_id").loc[pa.index]
    y = pa["target"].to_numpy()
    return {
        "a": a,
        "b": b,
        **paired_bootstrap(
            per_match_log_loss(pa[PCOLS].to_numpy(), y), per_match_log_loss(pb[PCOLS].to_numpy(), y)
        ),
    }


def run(protocol: dict) -> dict:
    table = load_model_table()
    locked = locked_params()
    for name in MODELS:  # the locked parameters must be the ones pre-registered
        if locked[name]["params"] != protocol["locked_hyperparameters"][name]:
            raise RuntimeError(f"{name}: model params differ from the pre-registered protocol")

    first, last = protocol["final_training_seasons"]
    train = seasons_between(table, first, last)
    test = seasons_between(table, *protocol["test_seasons"])
    logger.info("Final fit on %d matches, scoring %d test matches", len(train), len(test))

    frames = [
        _predict(n, locked[n]["params"], locked[n]["features"], train, test, n) for n in MODELS
    ]
    preds = pd.concat(frames, ignore_index=True)
    preds = pd.concat(
        [preds, _ensemble(preds, protocol["ensemble_members"], "ensemble")], ignore_index=True
    )
    market = test[["match_id", "season", "season_start_year", "target"]].assign(model="market")
    market = market.join(pd.DataFrame(market_probabilities(test), columns=PCOLS, index=test.index))
    preds = pd.concat([preds, market], ignore_index=True)

    core = core_feature_list(table)
    exploratory = []
    for label, spec in protocol.get("exploratory_models", {}).items():
        feats = select_features(core, spec["groups"])
        exploratory.append(_predict("logreg", spec["params"], feats, train, test, label))
    expl = pd.concat(exploratory, ignore_index=True) if exploratory else pd.DataFrame()

    primary = protocol["primary_model"]
    every = pd.concat([preds, expl], ignore_index=True)
    overall = metrics_table(every, ["model"]).sort_values("log_loss")
    by_season = metrics_table(every, ["model", "season"])
    paired = pd.DataFrame(
        [_paired(every, m, primary) for m in every["model"].unique() if m != primary]
    )
    p_primary = preds[preds["model"] == primary]
    ece = expected_calibration_error(p_primary[PCOLS].to_numpy(), p_primary["target"].to_numpy())

    # Enhanced vs core on identical 2025-26 matches.
    season_25 = test[test["season_start_year"] == 2025]
    enhanced_art = joblib.load(PROJECT_ROOT / "models" / "enhanced" / "stacked_logreg.joblib")
    enhanced = enhanced_art["model"]
    feats_core = enhanced_art["metadata"]["core_features"]
    enh = season_25[["match_id", "season", "season_start_year", "target"]].assign(model="enhanced")
    enh = enh.join(
        pd.DataFrame(
            enhanced.predict_proba(season_25[feats_core], season_25),
            columns=PCOLS,
            index=season_25.index,
        )
    )
    train_24 = seasons_between(table, first, 2024)
    refit = [
        _predict(
            n, locked[n]["params"], locked[n]["features"], train_24, season_25, f"{n}_refit_2024"
        )
        for n in ENSEMBLE_MEMBERS
    ]
    refit = pd.concat(refit, ignore_index=True)
    refit = pd.concat(
        [
            refit,
            _ensemble(refit, [f"{n}_refit_2024" for n in ENSEMBLE_MEMBERS], "ensemble_refit_2024"),
        ],
        ignore_index=True,
    )
    comp = pd.concat([preds[preds["season_start_year"] == 2025], enh, refit], ignore_index=True)
    comp_metrics = metrics_table(comp, ["model"]).sort_values("log_loss")
    comp_paired = pd.DataFrame(
        [
            _paired(comp, "enhanced", primary),
            _paired(
                comp,
                "enhanced",
                f"{primary}_refit_2024"
                if primary in ENSEMBLE_MEMBERS or primary == "ensemble"
                else primary,
            ),
            _paired(comp, "enhanced", "logreg"),  # the enhanced model's own base
            _paired(comp, "enhanced", "logreg_refit_2024"),
        ]
    )

    for name, df in [
        ("overall", overall),
        ("by_season", by_season),
        ("paired", paired),
        ("confidence", confidence_table(preds, primary)),
        ("draws", draw_table(preds)),
        ("enhanced_2025", comp_metrics),
        ("enhanced_2025_paired", comp_paired),
    ]:
        df.to_csv(REPORTS / f"test_{name}.csv", index=False)
    (PROJECT_ROOT / "models" / "evaluation").mkdir(parents=True, exist_ok=True)
    every.to_parquet(
        PROJECT_ROOT / "models" / "evaluation" / "test_predictions.parquet", index=False
    )

    headline = overall.set_index("model").loc[primary]
    return {
        "executed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "primary_model": primary,
        "headline": {
            k: float(headline[k]) for k in ["n", "log_loss", "brier", "rps", "accuracy", "macro_f1"]
        },
        "primary_ece": ece,
        "overall": overall.round(5).to_dict(orient="records"),
        "paired_vs_primary": paired.round(5).to_dict(orient="records"),
        "enhanced_2025": comp_metrics.round(5).to_dict(orient="records"),
        "enhanced_2025_paired": comp_paired.round(5).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time test-set evaluation.")
    parser.add_argument("--confirm", action="store_true", help="required: run the test now")
    parser.add_argument("--allow-rerun", action="store_true", help="run again (recorded)")
    args = parser.parse_args()
    setup_logging()
    if not args.confirm:
        raise SystemExit("Refusing to touch the test set without --confirm.")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    previous = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else None
    if previous and not args.allow_rerun:
        raise SystemExit("The test set was already evaluated; rerunning needs --allow-rerun.")

    results = run(protocol)
    if previous:
        results["reruns"] = previous.get("reruns", 0) + 1
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    protocol["status"] = f"executed {results['executed_at_utc']}"
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    logger.info("Headline (%s): %s", results["primary_model"], results["headline"])


if __name__ == "__main__":
    main()
