"""Phase 5: score the pre-registered 2026-27 forward test.

Follows reports/forward/forward_protocol.json. Every completed 2026-27 match
is predicted by the frozen models (hash-checked), with point-in-time features,
then compared with the paired bootstrap. Before all 380 matches are played the
result is labelled INTERIM: it is descriptive only and no decision follows.

    python -m src.predict.forward_eval            # full (interim) report
    python -m src.predict.forward_eval --dry-run  # integrity checks only, no metrics
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

import pandas as pd

from src.config import setup_logging
from src.models.calibration import paired_bootstrap, per_match_log_loss
from src.models.data import load_model_table
from src.models.evaluate import draw_table, metrics_table
from src.models.metrics import market_probabilities
from src.predict.engine import PCOLS, load_production_model, predict_matches
from src.predict.production import FORWARD_DIR, PROTOCOL_PATH, fingerprint

logger = logging.getLogger(__name__)

SEASON_MATCHES = 380
PRIMARY, CHALLENGER = "poisson_v1", "poisson_v2"


def check_integrity(protocol: dict, table: pd.DataFrame) -> dict[str, bool]:
    """Hashes are checked on load (hard stop). Fingerprints re-predict the
    reference season: a mismatch means features of past matches changed
    (e.g. a source corrected old data). It is recorded, not fatal."""
    ok = {}
    for name, entry in protocol["models"].items():
        art = load_production_model(name)
        ref = table[table["season_start_year"] == entry["fingerprint_season"]]
        ok[name] = fingerprint(art["model"], ref, art["features"]) == entry["fingerprint"]
        if not ok[name]:
            logger.warning("%s: fingerprint mismatch, past features have changed", name)
    return ok


def evaluate_forward(protocol: dict, table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    matches = table[table["season_start_year"] == protocol["forward_test_season"]]
    frames = [predict_matches(load_production_model(name), matches) for name in protocol["models"]]
    market = matches[["match_id", "season", "season_start_year", "target"]].reset_index(drop=True)
    market[PCOLS] = market_probabilities(matches)
    # Results that only FPL has published so far carry no odds: the market is
    # scored, and paired with v1, on the matches where it exists.
    market = market.dropna(subset=PCOLS)
    preds = pd.concat(frames + [market.assign(model="market")], ignore_index=True)

    def losses(model: str) -> pd.Series:
        p = preds[preds["model"] == model].set_index("match_id").sort_index()
        return pd.Series(
            per_match_log_loss(p[PCOLS].to_numpy(), p["target"].to_numpy()), index=p.index
        )

    base = losses(PRIMARY)
    paired = {}
    for m in preds["model"].unique():
        if m != PRIMARY:
            other = losses(m)
            paired[m] = paired_bootstrap(other.to_numpy(), base.loc[other.index].to_numpy())
    return preds, paired


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the 2026-27 forward test.")
    parser.add_argument("--dry-run", action="store_true", help="integrity checks only")
    args = parser.parse_args()
    setup_logging()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    table = load_model_table()
    integrity = check_integrity(protocol, table)
    n = int((table["season_start_year"] == protocol["forward_test_season"]).sum())
    if args.dry_run:
        print(json.dumps({"fingerprints_match": integrity, "completed_matches": n}, indent=2))
        return

    preds, paired = evaluate_forward(protocol, table)
    overall = metrics_table(preds, ["model"]).sort_values("log_loss")
    final = n >= SEASON_MATCHES
    verdict = paired[CHALLENGER]
    decision = (
        (
            "poisson_v2 replaces poisson_v1"
            if verdict["ci_high"] < 0
            else "poisson_v1 stays production"
        )
        if final
        else "none (interim: no decision before season end)"
    )
    now = datetime.now(UTC)
    result = {
        "evaluated_at_utc": now.isoformat(timespec="seconds"),
        "status": "FINAL" if final else "INTERIM",
        "completed_matches": n,
        "fingerprints_match": integrity,
        "overall": overall.round(5).to_dict(orient="records"),
        "paired_vs_poisson_v1": {
            m: {k: round(v, 5) for k, v in r.items()} for m, r in paired.items()
        },
        "draws": draw_table(preds).round(4).to_dict(orient="records"),
        "decision": decision,
    }
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    (FORWARD_DIR / f"forward_results_{now:%Y%m%d}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    history = FORWARD_DIR / "forward_history.csv"
    row = pd.DataFrame(
        [
            {
                "evaluated_at_utc": result["evaluated_at_utc"],
                "n": n,
                "status": result["status"],
                **{f"log_loss_{r['model']}": r["log_loss"] for r in result["overall"]},
                "v2_minus_v1": verdict["mean_diff"],
                "ci_low": verdict["ci_low"],
                "ci_high": verdict["ci_high"],
            }
        ]
    )
    row.to_csv(history, mode="a", header=not history.exists(), index=False)
    print(f"{result['status']}: {n} matches. Decision: {decision}")
    print(
        overall[["model", "n", "log_loss", "brier", "rps", "accuracy"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
