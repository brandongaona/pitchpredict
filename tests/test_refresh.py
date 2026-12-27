"""The scheduled refresh, end to end and offline.

A synthetic two-season, 20-club league is written as RAW source files, so the
real merge, feature, prediction and record code all run. Only the download and
the clock are replaced.
"""

import json
import shutil
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.config
from src.config import PROJECT_ROOT, load_config
from src.dashboard import data as dashboard_data
from src.data import download, pipeline
from src.data.teams import FPL_CODE_TO_TEAM
from src.features.build import build_and_save
from src.models.data import core_feature_list, load_model_table
from src.models.estimators import PoissonOutcomeModel, build_model
from src.predict import engine, production, records, refresh
from tests.conftest import round_robin

NOW = pd.Timestamp("2026-12-28 09:00", tz="UTC")  # a Monday; rounds are on Saturdays
CODES = sorted(FPL_CODE_TO_TEAM)[:20]


def season_frame(start: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for week, matches in enumerate(round_robin(CODES)):
        kickoff = pd.Timestamp(start, tz="UTC") + timedelta(weeks=week, hours=15)
        for home, away in matches:
            rows.append((week + 1, kickoff, home, away, rng.poisson(1.5), rng.poisson(1.1)))
    return pd.DataFrame(rows, columns=["gw", "kickoff", "home", "away", "hg", "ag"])


class League:
    """Editable copy of the current season, written out as both sources see it."""

    def __init__(self, root):
        self.root = root
        self.past = season_frame("2025-08-16", seed=1)
        self.current = season_frame("2026-08-15", seed=2)
        self.current["finished"] = self.current["kickoff"] < NOW
        self.downloaded_at = NOW - timedelta(hours=1)

    def write(self, skip_gameweek: int | None = None):
        self._football_data(self.past, 2025)
        self._football_data(self.current[self.current["finished"]], 2026)
        for gw, rows in self.current.groupby("gw"):
            if gw == skip_gameweek:
                continue
            path = download.fpl_raw_path(
                "2026-2027", f"By Tournament/Premier League/GW{gw}/matches.csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "gameweek": gw,
                    "kickoff_time": rows["kickoff"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "home_team": rows["home"],
                    "away_team": rows["away"],
                    "home_score": rows["hg"].where(rows["finished"]),
                    "away_score": rows["ag"].where(rows["finished"]),
                    "finished": rows["finished"],
                }
            ).to_csv(path, index=False)
        stamp = {"downloaded_at": self.downloaded_at.isoformat(), "sha256": "x"}
        manifest = src.config.project_path("manifest")
        manifest.write_text(
            json.dumps(
                {
                    "data/raw/football_data/EPL_2026_2027.csv": stamp,
                    "data/raw/fpl_core_insights/2026-2027/GW1/matches.csv": stamp,
                }
            )
        )

    @staticmethod
    def _football_data(rows, year):
        path = download.football_data_path(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        local = rows["kickoff"].dt.tz_convert("Europe/London")
        out = pd.DataFrame(
            {
                "Div": "E0",
                "Date": local.dt.strftime("%d/%m/%Y"),
                "Time": local.dt.strftime("%H:%M"),
                "HomeTeam": rows["home"].map(FPL_CODE_TO_TEAM),
                "AwayTeam": rows["away"].map(FPL_CODE_TO_TEAM),
                "FTHG": rows["hg"],
                "FTAG": rows["ag"],
                "FTR": np.select(
                    [rows["hg"] > rows["ag"], rows["hg"] < rows["ag"]], ["H", "A"], "D"
                ),
                "HS": rows["hg"] * 3 + 5,
                "AS": rows["ag"] * 3 + 4,
                "HST": rows["hg"] + 2,
                "AST": rows["ag"] + 2,
                "HC": 5,
                "AC": 4,
            }
        )
        out.to_csv(path, index=False)

    def next_round(self) -> pd.Index:
        return self.current.index[self.current["kickoff"] > NOW][:10]


def redirect(monkeypatch, root) -> None:
    """Point every path and the season range at the synthetic project."""
    cfg = load_config()
    monkeypatch.setitem(cfg, "seasons", {"first_start_year": 2025, "last_start_year": 2026})
    fpl = cfg["fpl_core_insights"]
    monkeypatch.setitem(fpl, "seasons", {"2026-2027": fpl["seasons"]["2026-2027"]})
    for module in (src.config, download, engine, production, records):
        monkeypatch.setattr(module, "PROJECT_ROOT", root)
    for module in (engine, production, records):
        monkeypatch.setattr(module, "PROTOCOL_PATH", root / "protocol.json")
    monkeypatch.setattr(production, "PRODUCTION_DIR", root)
    monkeypatch.setattr(records, "PREDICTIONS_DIR", root / "predictions")


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Built once: raw files, processed tables, features and two frozen models."""
    root = tmp_path_factory.mktemp("template")
    with pytest.MonkeyPatch.context() as monkeypatch:
        redirect(monkeypatch, root)
        League(root).write()
        pipeline.run(skip_download=True)
        build_and_save()
        table = load_model_table()
        features = core_feature_list(table)
        train = table[table["season_start_year"] == 2025]
        entries = {}
        for name, extra in {"poisson_v1": {}, "poisson_v2": {"dixon_coles": True}}.items():
            model = build_model("poisson", {"alpha": 1.0, **extra}).fit(train[features], train)
            path = root / f"{name}.joblib"
            joblib.dump({"model": model, "name": name, "features": features}, path)
            entries[name] = {"file": path.name, "sha256": production.sha256(path)}
        entries["poisson_v2"]["rho"] = -0.04
        protocol = {
            "registered_at_utc": "2026-08-01T00:00:00+00:00",
            "forward_test_season": 2026,
            "models": entries,
        }
        (root / "protocol.json").write_text(json.dumps(protocol))
    return root


@pytest.fixture
def league(template, tmp_path, monkeypatch):
    root = tmp_path / "project"
    shutil.copytree(template, root)
    redirect(monkeypatch, root)
    empty = {"football_data": [], "fpl_core_insights": []}
    monkeypatch.setattr(refresh, "download_all", lambda: empty)

    def no_training(*args, **kwargs):
        raise AssertionError("the refresh must never fit a model")

    monkeypatch.setattr(PoissonOutcomeModel, "fit", no_training)
    monkeypatch.setattr(production, "restore", no_training)
    return League(root)


def snapshot(folder) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def saved():
    return snapshot(records.PREDICTIONS_DIR / "records")


def run(monkeypatch, *args) -> tuple[int, dict]:
    """The command-line entry point with a fixed clock."""

    class Clock(refresh.datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.to_pydatetime()

    monkeypatch.setattr(refresh, "datetime", Clock)
    monkeypatch.setattr("sys.argv", ["refresh", *args])
    code = refresh.main()
    return code, json.loads((records.PREDICTIONS_DIR / "last_refresh.json").read_text())


def test_refresh_records_both_frozen_models_without_training(league, monkeypatch):
    code, status = run(monkeypatch)
    assert code == 0 and status["status"] == "ok"
    log = records.load_records()
    assert log.groupby("model").size().to_dict() == {"poisson_v1": 10, "poisson_v2": 10}
    assert list(log.columns) == records.COLUMNS and log.notna().all().all()
    assert (pd.to_datetime(log["predicted_at_utc"]) < pd.to_datetime(log["kickoff_utc"])).all()


def test_rerunning_with_the_same_data_writes_nothing(league, monkeypatch):
    run(monkeypatch)
    before = saved()
    code, status = run(monkeypatch)
    assert code == 0 and status["new_forecasts"] == 0
    assert saved() == before and len(before) == 1


def test_new_information_adds_a_file_and_keeps_the_old_one(league, monkeypatch):
    run(monkeypatch)
    before = saved()
    played = league.current.index[league.current["finished"]][-1]
    league.current.loc[played, "hg"] += 3  # the source corrects a score
    league.write()
    assert refresh.refresh(now=NOW + timedelta(hours=1))["new_forecasts"] > 0
    after = saved()
    assert len(after) == 2 and before.items() <= after.items()


def test_moved_fixture_gets_a_new_forecast_for_the_new_date(league, monkeypatch):
    run(monkeypatch)
    moved = league.next_round()[0]
    league.current.loc[moved, "kickoff"] += timedelta(days=2)
    league.write()
    refresh.refresh(now=NOW + timedelta(hours=1))
    log = records.load_records()
    latest = log.drop_duplicates(["match_id", "model"], keep="last")
    changed = log[log.duplicated(["match_id", "model"])]
    assert len(changed) == 2 and changed["match_id"].nunique() == 1  # one match, two models
    assert (pd.to_datetime(latest["kickoff_utc"]) > NOW).all()


def test_postponed_fixture_without_a_date_is_reported_not_predicted(league, monkeypatch):
    league.current.loc[league.next_round()[0], "kickoff"] = pd.NaT
    league.write()
    code, status = run(monkeypatch)
    assert code == 0 and len(status["unscheduled_fixtures"]) == 1
    assert status["unscheduled_fixtures"][0] not in set(records.load_records()["match_id"])


def test_one_postponed_past_fixture_is_tolerated_and_blocks_only_its_clubs(league, monkeypatch):
    last = league.current.index[league.current["kickoff"] < NOW - timedelta(days=5)][-1]
    league.current.loc[last, "finished"] = False
    (records.project_path("processed") / "matches.parquet").unlink()  # it was never a result
    league.write()
    code, status = run(monkeypatch)
    assert code == 0 and len(status["overdue_fixtures"]) == 1
    clubs = {FPL_CODE_TO_TEAM[c] for c in league.current.loc[last, ["home", "away"]]}
    log = records.load_records()
    assert len(log) and not clubs & (set(log["home_team"]) | set(log["away_team"]))


def failed_result():
    path = download.football_data_path(2026)
    return download.DownloadResult(path, "https://example.test", "failed", "HTTP 503")


def break_download(league, monkeypatch):
    results = {"football_data": [failed_result()], "fpl_core_insights": []}
    monkeypatch.setattr(refresh, "download_all", lambda: results)


def break_age(league, monkeypatch):
    league.downloaded_at = NOW - timedelta(hours=30)
    league.write()


def break_gameweek(league, monkeypatch):
    path = download.fpl_raw_path("2026-2027", "By Tournament/Premier League/GW30/matches.csv")
    path.unlink()


def break_lost_result(league, monkeypatch):
    league.current.loc[league.current.index[league.current["finished"]][-1], "finished"] = False
    league.write()


def break_stalled(league, monkeypatch):
    (records.project_path("processed") / "matches.parquet").unlink()
    league.current.loc[league.current["kickoff"] > NOW - timedelta(days=10), "finished"] = False
    league.write()


def break_model(league, monkeypatch):
    (league.root / "poisson_v2.joblib").write_bytes(b"altered")


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (break_download, "unavailable"),
        (break_age, "h old"),
        (break_gameweek, "expected 380"),
        (break_lost_result, "disappeared"),
        (break_stalled, "stalled"),
        (break_model, "differs from the registered model"),
    ],
)
def test_bad_input_fails_safely(league, monkeypatch, break_it, message):
    break_it(league, monkeypatch)
    before = snapshot(records.project_path("processed"))
    code, status = run(monkeypatch)
    assert code == 1 and status["status"] == "failed" and message in status["error"]
    assert saved() == {}
    assert snapshot(records.project_path("processed")) == before  # last good tables kept


# ------------------------------- the dashboard on the same synthetic project -- #
@pytest.fixture
def dashboard(league, monkeypatch):
    root = league.root
    for name, value in {
        "PROJECT_ROOT": root,
        "PROCESSED": src.config.project_path("processed"),
        "PROTOCOL_PATH": root / "protocol.json",
        "FORWARD_DIR": root,
        "PREDICTIONS_DIR": root / "predictions",
    }.items():
        monkeypatch.setattr(dashboard_data, name, value)

    def open_app() -> AppTest:
        st.cache_data.clear()
        st.cache_resource.clear()
        app = PROJECT_ROOT / "src" / "dashboard" / "app.py"
        return AppTest.from_file(str(app), default_timeout=60).run()

    yield league, open_app
    st.cache_data.clear()
    st.cache_resource.clear()


def test_dashboard_shows_model_versions_and_a_failed_refresh(dashboard):
    league, open_app = dashboard
    refresh.write_status(
        {"status": "failed", "started_at_utc": "2026-12-28T09:00:00+00:00", "error": "x"}
    )
    app = open_app()
    assert not app.exception and not app.error
    version = json.loads((league.root / "protocol.json").read_text())["models"]["poisson_v1"]
    assert version["sha256"][:8] in app.caption[0].value
    assert any("last refresh" in w.value for w in app.warning)


@pytest.mark.parametrize(
    ("break_it", "message", "fix"),
    [
        (lambda root: shutil.rmtree(root / "data" / "processed"), "No match data", "pipeline"),
        (lambda root: (root / "poisson_v1.joblib").unlink(), "missing", "--restore"),
        (lambda root: (root / "poisson_v1.joblib").write_bytes(b"x"), "altered", "--restore"),
    ],
)
def test_dashboard_explains_problems_instead_of_crashing(dashboard, break_it, message, fix):
    league, open_app = dashboard
    break_it(league.root)
    app = open_app()
    assert not app.exception
    assert message in app.error[0].value and fix in app.code[0].value


def test_data_status_warns_about_old_sources_and_overdue_matches(dashboard):
    fixtures = dashboard_data.load_fixture_features()
    assert dashboard_data.data_status(fixtures, NOW)["warnings"] == []
    late = dashboard_data.data_status(fixtures, NOW + timedelta(days=10))["warnings"]
    assert any("days old" in w for w in late) and any("No result yet" in w for w in late)
