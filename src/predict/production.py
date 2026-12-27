"""Phase 5: tune the v2 model, freeze the production models, pre-register
the 2026-27 forward test.

  v1 = Poisson model as locked in Phase 3 (alpha only)            -> production
  v2 = v1 + Dixon-Coles low-score correction + time-decay weights -> challenger

The v2 half-life is tuned on 2018-19 .. 2025-26 (the Phase 4 test seasons
are allowed only because their one-time evaluation has already run).
Both models are then refit on every completed season up to 2025-26 and
frozen: models/production/*.joblib plus reports/forward/forward_protocol.json,
which records file hashes and a prediction fingerprint. The protocol is
written once; the 2026-27 matches are never used to build or choose anything.

Trained models are not in git. On a new machine, ``--restore`` refits them from
the registration and keeps them only if the prediction fingerprints match.

Run:  python -m src.predict.production --restore
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, project_path, setup_logging
from src.models.calibration import per_match_log_loss
from src.models.data import core_feature_list, load_model_table, seasons_between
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


def check_tuning_seasons(last: int, cfg: dict) -> None:
    """Tuning may never reach the forward-test season, and may include the
    Phase 4 test seasons only once their one-time evaluation has been run."""
    if last >= cfg["production"]["forward_test_season"]:
        raise ValueError("v2 tuning must end before the forward-test season")
    test_first = cfg["models"]["core_split"]["test"][0]
    results = project_path("reports") / "models" / "test_results.json"
    if last >= test_first and not results.exists():
        raise ValueError("Test seasons can be tuning data only after the one-time test evaluation")


def tune_v2(table: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window CV of the half-life (Dixon-Coles on), pre-test seasons only."""
    cfg = load_config()
    first_train = cfg["models"]["core_split"]["train"][0]
    first, last = cfg["production"]["v2"]["tune_seasons"]
    check_tuning_seasons(last, cfg)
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
            rows.append(
                {
                    "halflife_days": halflife,
                    "dixon_coles": dc,
                    "cv_log_loss": float(np.mean(losses)),
                    "mean_rho": float(np.mean(rhos)),
                    **{f"season_{first + i}": v for i, v in enumerate(losses)},
                }
            )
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


def freeze(force: bool = False, reason: str = "") -> dict:
    previous = None
    if PROTOCOL_PATH.exists():
        if not force:
            raise SystemExit(f"{PROTOCOL_PATH} exists: the forward test is already registered.")
        previous = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        evaluated = list(FORWARD_DIR.glob("forward_results_*.json"))
        if evaluated:
            raise SystemExit(
                "The forward test has already been scored; it cannot be re-registered."
            )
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
        "registered_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "forward_test_season": season,
        "training_seasons": prod["train"],
        "training_matches": int(len(train)),
        "n_features": len(v1_spec()["features"]),
        "models": models,
        "v2_halflife_days": halflife,
        "v2_tuning": "expanding-window CV on seasons "
        f"{prod['v2']['tune_seasons'][0]}..{prod['v2']['tune_seasons'][1]} "
        "(see v2_tuning.csv); the forward-test season is never used",
        "evaluation_matches": "every completed 2026-27 Premier League match",
        "primary_comparison": "poisson_v2 vs poisson_v1: mean per-match log-loss difference, "
        "paired bootstrap 95% CI (5000 resamples, seed 42)",
        "decision_rule": "at season end (all 380 matches), poisson_v2 replaces poisson_v1 as "
        "production only if the upper end of the 95% CI is below 0; "
        "otherwise poisson_v1 stays",
        "interim_looks": "allowed and labelled interim; no model, parameter or rule may change "
        "because of them, and no decision is taken before season end",
        "secondary": [
            "poisson_v2_dc_only and poisson_v2_decay_only (which part helps)",
            "market benchmark (normalised inverse average odds)",
            "Brier, RPS, accuracy, draw calibration",
        ],
    }
    history = (previous or {}).get("registration_history", [])
    if previous:
        history = history + [
            {
                "registered_at_utc": previous["registered_at_utc"],
                "v2_halflife_days": previous["v2_halflife_days"],
                "v2_tuning": previous["v2_tuning"],
                "superseded_because": reason,
                "scored_before_superseded": False,
            }
        ]
    protocol["registration_history"] = history
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return protocol


def restored_hashes() -> dict[str, str]:
    """File hashes of models rebuilt by ``restore`` (empty if none were)."""
    path = PRODUCTION_DIR / "restored.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def restore() -> list[str]:
    """Rebuild missing production models from the existing registration.

    Never changes the registration or an existing model file. Pickle bytes
    differ between machines, so a refit is judged by its predictions: they
    must reproduce the registered fingerprint, otherwise nothing is saved.
    """
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    missing = {
        name: entry
        for name, entry in protocol["models"].items()
        if not (PRODUCTION_DIR / f"{name}.joblib").exists()
    }
    if not missing:
        return []
    table = load_model_table()
    features = core_feature_list(table)
    train = seasons_between(table, *protocol["training_seasons"])
    artifacts = {}
    for name, entry in missing.items():
        model = build_model("poisson", entry["params"]).fit(train[features], train)
        reference = table[table["season_start_year"] == entry["fingerprint_season"]]
        if fingerprint(model, reference, features) != entry["fingerprint"]:
            raise RuntimeError(
                f"{name}: the refit does not reproduce the registered predictions "
                "(different source data or library versions); nothing was saved"
            )
        artifacts[name] = {
            "model": model,
            "name": name,
            "params": entry["params"],
            "features": features,
        }
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    hashes = restored_hashes()
    for name, artifact in artifacts.items():
        path = PRODUCTION_DIR / f"{name}.joblib"
        joblib.dump(artifact, path)
        hashes[name] = sha256(path)
    (PRODUCTION_DIR / "restored.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return list(artifacts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze production models (once).")
    parser.add_argument(
        "--restore", action="store_true", help="rebuild missing model files from the registration"
    )
    parser.add_argument(
        "--force", action="store_true", help="re-register (only before any forward-test scoring)"
    )
    parser.add_argument("--reason", default="", help="why it is re-registered (recorded)")
    args = parser.parse_args()
    setup_logging()
    if args.restore:
        names = restore()
        print(f"Restored and verified: {names}" if names else "All production models present")
        return
    if args.force and not args.reason:
        raise SystemExit("--force needs --reason")
    protocol = freeze(force=args.force, reason=args.reason)
    print(json.dumps({k: protocol[k] for k in ("v2_halflife_days", "training_matches")}, indent=2))
    print(pd.read_csv(FORWARD_DIR / "v2_tuning.csv").round(4).to_string(index=False))
    for name, m in protocol["models"].items():
        print(name, m["params"], "rho", round(m["rho"], 4))


if __name__ == "__main__":
    main()
