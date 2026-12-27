"""Immutable prediction records.

Every run that makes a new forecast writes ONE new file,
``reports/predictions/records/<UTC time>.csv``. Files are created exclusively
and never edited, so no run can change an earlier forecast.

A forecast is new when the kickoff, model, feature settings or model inputs
differ from that match's latest record. Re-running with the same information
therefore writes nothing.

``prediction_log.csv`` holds the forecasts made before this format existed. It
is read, never written.

The registered 2026-27 forward test does NOT read these records: it re-predicts
every completed match with the frozen models at kickoff-time information (see
reports/forward/forward_protocol.json). Records are the public evidence that
forecasts existed before kickoff.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT, load_config, project_path
from src.predict.engine import PCOLS, predict_matches
from src.predict.production import PROTOCOL_PATH, sha256

PREDICTIONS_DIR = project_path("reports") / "predictions"

# A forecast with the same key as the match's latest one carries no new information.
KEY = ["match_id", "kickoff_utc", "model", "model_sha256", "feature_config", "input_hash"]
COLUMNS = [
    "predicted_at_utc", "information_cutoff_utc", "kickoff_utc", "match_id", "season",
    "home_team", "away_team", "model", "model_sha256", "model_file_sha256", "feature_config",
    "input_hash", *PCOLS, "exp_goals_home", "exp_goals_away", "top_scorelines",
    "latest_result_date", "features_built_at_utc", "source_fingerprint",
    "football_data_downloaded_at_utc", "football_data_sha256",
    "fpl_downloaded_at_utc", "fpl_sha256",
]  # fmt: skip


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def feature_config_version(features: list[str]) -> str:
    """Changes if any feature setting, or the model's feature list, changes."""
    return _digest({"settings": load_config()["features"], "features": features})


def input_hashes(rows: pd.DataFrame, features: list[str]) -> list[str]:
    """One hash per match of the exact numbers the model reads."""
    values = rows[features].astype(float).round(10)
    return [_digest([None if pd.isna(v) else v for v in row]) for row in values.to_numpy()]


def source_metadata() -> dict[str, str]:
    """Where the current season's data came from, and when it was downloaded.

    ``information_cutoff_utc`` is the latest download: nothing published after
    it can have influenced a forecast. Each source's own time is its OLDEST
    file, which is the honest answer to "how fresh is this source?".
    """
    start = load_config()["production"]["forward_test_season"]
    manifest = json.loads(project_path("manifest").read_text(encoding="utf-8"))
    parts = {
        "football_data": f"football_data/EPL_{start}_{start + 1}.csv",
        "fpl": f"fpl_core_insights/{start}-{start + 1}/",
    }
    out, times = {}, []
    for source, part in parts.items():
        entries = {k: v for k, v in manifest.items() if part in k}
        if not entries:
            raise FileNotFoundError(f"The download manifest has no {source} files for {start}")
        downloaded = sorted(v["downloaded_at"] for v in entries.values())
        times += downloaded
        out[f"{source}_downloaded_at_utc"] = downloaded[0]
        out[f"{source}_sha256"] = _digest({k: v["sha256"] for k, v in entries.items()})
    out["information_cutoff_utc"] = max(times)
    return out


def feature_metadata() -> dict[str, str]:
    schema = json.loads(
        (project_path("processed") / "feature_schema.json").read_text(encoding="utf-8")
    )
    return {
        "features_built_at_utc": schema["built_at_utc"],
        "source_fingerprint": schema["source_fingerprint"],
        "latest_result_date": schema["data_last_match_date"],
    }


def build_records(artifact: dict, rows: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Predict ``rows`` and attach everything needed to audit the forecast later."""
    entry = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))["models"][artifact["name"]]
    out = predict_matches(artifact, rows)
    out["predicted_at_utc"] = now.isoformat(timespec="seconds")
    out["kickoff_utc"] = _iso(out["kickoff_utc"])
    out["model_sha256"] = entry["sha256"]
    out["model_file_sha256"] = sha256(PROJECT_ROOT / entry["file"])
    out["feature_config"] = feature_config_version(artifact["features"])
    out["input_hash"] = input_hashes(rows, artifact["features"])
    for column, value in {**source_metadata(), **feature_metadata()}.items():
        out[column] = value
    return out[COLUMNS]


def _iso(times: pd.Series) -> pd.Series:
    """One text format for times, so keys compare equal after a CSV round trip."""
    return pd.to_datetime(times, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def check_records(records: pd.DataFrame) -> None:
    """Refuse anything that is not a complete, genuinely pre-match forecast."""
    problems = []
    if records[[c for c in COLUMNS if c != "season"]].isna().any().any():
        problems.append("a field is missing")
    if not (records[PCOLS].sum(axis=1).sub(1).abs() < 1e-6).all():
        problems.append("probabilities do not sum to 1")
    made, kickoff, info = (
        pd.to_datetime(records[c], utc=True)
        for c in ("predicted_at_utc", "kickoff_utc", "information_cutoff_utc")
    )
    if not (made < kickoff).all():
        problems.append("a forecast was made at or after kickoff")
    if not (info <= made).all():
        problems.append("the information cutoff is later than the forecast")
    if records.duplicated(["match_id", "model"]).any():
        problems.append("a match appears twice for one model")
    if problems:
        raise ValueError("Predictions not saved: " + "; ".join(problems))


def record_files() -> list:
    return sorted((PREDICTIONS_DIR / "records").glob("*.csv"))


def load_records() -> pd.DataFrame:
    """Every forecast ever made: the original log plus all record files."""
    legacy = PREDICTIONS_DIR / "prediction_log.csv"
    frames = [pd.read_csv(p) for p in ([legacy] if legacy.exists() else []) + record_files()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save_records(records: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Write the forecasts that are new to a new file; return just those rows."""
    check_records(records)
    # File names are UTC times, so concatenating them keeps chronological order.
    known = [pd.read_csv(p, usecols=KEY, dtype=str) for p in record_files()]
    if known:
        latest = pd.concat(known).drop_duplicates(["match_id", "model"], keep="last")
        seen = set(latest[KEY].itertuples(index=False, name=None))
        is_new = [k not in seen for k in records[KEY].itertuples(index=False, name=None)]
        records = records[is_new]
    if records.empty:
        return records
    folder = PREDICTIONS_DIR / "records"
    folder.mkdir(parents=True, exist_ok=True)
    # Mode "x" fails if the file exists: an earlier forecast can't be overwritten.
    with open(folder / f"{now:%Y%m%dT%H%M%SZ}.csv", "x", encoding="utf-8", newline="") as fh:
        records.to_csv(fh, index=False, lineterminator="\n")
    return records
