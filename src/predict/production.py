"""Phase 5: tune the v2 model, freeze the production models, pre-register
the 2026-27 forward test.

  v1 = Poisson model as locked in Phase 3 (alpha only)            -> production
  v2 = v1 + Dixon-Coles low-score correction + time-decay weights -> challenger

The v2 half-life is tuned only on pre-test seasons (2018-19 .. 2023-24).
Both models are then refit on every completed season up to 2025-26 and
frozen: models/production/*.joblib plus reports/forward/forward_protocol.json,
which records file hashes and a prediction fingerprint. The protocol is
written once; the 2026-27 matches are never used to build or choose anything.

Run:  python -m src.predict.production
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, project_path, setup_logging
from src.models.calibration import per_match_log_loss
from src.models.data import load_model_table, seasons_between
from src.models.estimators import build_model

logger = logging.getLogger(__name__)

PRODUCTION_DIR = PROJECT_ROOT / "models" / "production"
FORWARD_DIR = project_path("reports") / "forward"
PROTOCOL_PATH = FORWARD_DIR / "forward_protocol.json"


def v1_spec() -> dict:
    """Features and alpha of the Phase 3 Poisson model."""
    meta = json.loads((PROJECT_ROOT / "models" / "core" / "poisson.json").read_text())
    return {"params": meta["params"], "features": meta["features"]}


def model_specs(halflife_days: float | None) -> dict[str, dict]:
    """The frozen models: v1, v2 and v2's two parts on their own (secondary)."""
    base = v1_spec()
    alpha = base["params"]["alpha"]
    def spec(**extra):
        return {"params": {"alpha": alpha, **extra}, "features": base["features"]}
    return {
        "poisson_v1": spec(),
        "poisson_v2": spec(dixon_coles=True, halflife_days=halflife_days),
        "poisson_v2_dc_only": spec(dixon_coles=True),
        "poisson_v2_decay_only": spec(halflife_days=halflife_days),
    }


def tune_v2(table: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window CV of the half-life (Dixon-Coles on), pre-test seasons only."""
    cfg = load_config()
    first_train = cfg["models"]["core_split"]["train"][0]
    first, last = cfg["production"]["v2"]["tune_seasons"]
    test_first = cfg["models"]["core_split"]["test"][0]
    if last >= test_first:
        raise ValueError("v2 tuning seasons must end before the test seasons")
    base = v1_spec()
    rows = []
    for halflife in cfg["production"]["v2"]["halflife_days_grid"]:
        for dc in (False, True):
            params = {**base["params"], "dixon_coles": dc, "halflife_days": halflife}
            losses, rhos = [], []
            for season in range(first, last + 1):
                train = seasons_between(table, first_train, season - 1)
                valid = table[table["season_start_year"] == season]
                model = build_model("poisson", params).fit(train[base["features"]], train)
                proba = model.predict_proba(valid[base["features"]])
                losses.append(per_match_log_loss(proba, valid["target"].to_numpy()).mean())
                rhos.append(model.rho_)
            rows.append({"halflife_days": halflife, "dixon_coles": dc,
                         "cv_log_loss": float(np.mean(losses)), "mean_rho": float(np.mean(rhos)),
                         **{f"season_{first + i}": v for i, v in enumerate(losses)}})
            logger.info("half-life %-6s DC %-5s CV log loss %.4f", halflife, dc, np.mean(losses))
    return pd.DataFrame(rows)


def choose_halflife(cv: pd.DataFrame) -> float | None:
    """Best half-life with Dixon-Coles on; refuse an edge value (extend the grid)."""
    grid = load_config()["production"]["v2"]["halflife_days_grid"]
    dc = cv[cv["dixon_coles"]].reset_index(drop=True)
    best = dc.loc[dc["cv_log_loss"].idxmin(), "halflife_days"]
    best = None if pd.isna(best) else float(best)
    finite = [h for h in grid if h is not None]
    if best is not None and best == min(finite):
        raise RuntimeError(f"Best half-life {best} is on the grid edge: extend the grid")
    return best


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(model, frame: pd.DataFrame, features: list[str]) -> str:
    """Hash of rounded predictions on a fixed past season: proves a model (and
    the features it reads) are unchanged, independent of pickle bytes."""
    proba = np.round(model.predict_proba(frame[features]), 6)
    return hashlib.sha256(proba.tobytes()).hexdigest()


def freeze(force: bool = False) -> dict:
    if PROTOCOL_PATH.exists() and not force:
        raise SystemExit(f"{PROTOCOL_PATH} exists: the forward test is already registered.")
    cfg = load_config()
    prod = cfg["production"]
    table = load_model_table()
    season = prod["forward_test_season"]
    if (table["season_start_year"] > season).any():
        raise RuntimeError("Data contains seasons after the forward-test season")

    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    cv = tune_v2(table)
    cv.to_csv(FORWARD_DIR / "v2_tuning.csv", index=False)
    halflife = choose_halflife(cv)

    train = seasons_between(table, *prod["train"])
    reference = table[table["season_start_year"] == prod["train"][1]]
    models = {}
    for name, spec in model_specs(halflife).items():
        model = build_model("poisson", spec["params"]).fit(train[spec["features"]], train)
        path = PRODUCTION_DIR / f"{name}.joblib"
        joblib.dump({"model": model, "name": name, **spec}, path)
        models[name] = {
            "file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256(path),
            "params": spec["params"],
            "rho": model.rho_,
            "fingerprint_season": prod["train"][1],
            "fingerprint": fingerprint(model, reference, spec["features"]),
        }
        logger.info("Froze %s (rho %.4f)", name, model.rho_)

    protocol = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forward_test_season": season,
        "training_seasons": prod["train"],
        "training_matches": int(len(train)),
        "n_features": len(v1_spec()["features"]),
        "models": models,
        "v2_halflife_days": halflife,
        "v2_tuning": "expanding-window CV on seasons "
                     f"{prod['v2']['tune_seasons'][0]}..{prod['v2']['tune_seasons'][1]} "
                     "(see v2_tuning.csv); no test or forward-test season used",
        "evaluation_matches": "every completed 2026-27 Premier League match",
        "primary_comparison": "poisson_v2 vs poisson_v1: mean per-match log-loss difference, "
                              "paired bootstrap 95% CI (5000 resamples, seed 42)",
        "decision_rule": "at season end (all 380 matches), poisson_v2 replaces poisson_v1 as "
                         "production only if the upper end of the 95% CI is below 0; "
                         "otherwise poisson_v1 stays",
        "interim_looks": "allowed and labelled interim; no model, parameter or rule may change "
                         "because of them, and no decision is taken before season end",
        "secondary": ["poisson_v2_dc_only and poisson_v2_decay_only (which part helps)",
                      "market benchmark (normalised inverse average odds)",
                      "Brier, RPS, accuracy, draw calibration"],
    }
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze production models (once).")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing forward-test registration")
    args = parser.parse_args()
    setup_logging()
    protocol = freeze(force=args.force)
    print(json.dumps({k: protocol[k] for k in ("v2_halflife_days", "training_matches")}, indent=2))
    print(pd.read_csv(FORWARD_DIR / "v2_tuning.csv").round(4).to_string(index=False))
    for name, m in protocol["models"].items():
        print(name, m["params"], "rho", round(m["rho"], 4))


if __name__ == "__main__":
    main()
