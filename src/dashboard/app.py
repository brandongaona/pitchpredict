"""PitchPredict dashboard.

Run from the repository root:   streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # make `src.` importable

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.dashboard import data  # noqa: E402
from src.features.build import StaleFeaturesError, assert_features_current  # noqa: E402
from src.predict.engine import ModelIntegrityError  # noqa: E402

# Colours: validated categorical slots 1-3 (identity), one sequential blue
# ramp (magnitude), recessive greys for chrome. Text never uses series colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
HOME, DRAW, AWAY = SERIES[0], SERIES[1], SERIES[2]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

st.set_page_config(page_title="PitchPredict", page_icon="⚽", layout="wide")


def style(fig: go.Figure, height: int, **layout) -> go.Figure:
    fig.update_layout(
        height=height,
        template="none",
        font=dict(family=FONT, color=INK_2, size=13),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=10, r=10, t=30, b=10),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(family=FONT, color=INK)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(color=INK_2),
            traceorder="normal",
        ),
        **layout,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, config=CHART_CONFIG, theme=None)


# ------------------------------------------------------------------ data -- #
@st.cache_data(ttl=600)
def load():
    assert_features_current()
    return data.load_fixture_features(), data.load_match_features()


@st.cache_resource(ttl=600)
def predictions():
    fixtures, _ = load()
    return data.upcoming_predictions(fixtures)


def stop(message: str, commands: str) -> None:
    """Explain what is wrong and how to fix it, instead of a traceback."""
    st.title("PitchPredict")
    st.error(message)
    st.code(commands, language="bash")
    st.stop()


REBUILD = "python -m src.data.pipeline\npython -m src.features.build"

try:
    fixtures, matches = load()
except FileNotFoundError:
    stop("No match data here yet. Build it once with:", REBUILD)
except StaleFeaturesError:
    stop("The features are older than the match data. Rebuild them with:", REBUILD)

try:
    preds, artifact = predictions()
except FileNotFoundError:
    stop(
        "The production model file is missing. Restore it with:",
        "python -m src.predict.production --restore",
    )
except ModelIntegrityError:
    stop(
        "The production model file was altered, so predictions are switched off. "
        "Put the registered file back, or delete the altered one and run:",
        "python -m src.predict.production --restore",
    )

fresh = data.freshness(matches)
versions = data.model_versions()
status = data.data_status(fixtures)
current = versions.iloc[0]
oldest = max(status["age_hours"].values())

st.title("PitchPredict")
st.caption(
    f"Premier League outcome probabilities · model `{current['model']}` "
    f"(version `{current['version']}`, frozen {pd.Timestamp(current['registered']):%d %b %Y}) · "
    f"latest result {fresh['latest_result']:%d %b %Y} · "
    f"data checked {'under 1' if oldest < 1 else f'{oldest:.0f}'} h ago"
)
for message in status["warnings"]:
    st.warning(message)
with st.expander("Data and model status"):
    st.dataframe(
        versions,
        hide_index=True,
        column_config={
            "model": "Model",
            "role": "Role",
            "version": "Version",
            "registered": "Registered",
            "file": "File check",
        },
    )
    ages = " · ".join(f"{name}: {hours:.0f} h ago" for name, hours in status["age_hours"].items())
    built = pd.Timestamp(fresh["built_at_utc"])
    st.caption(f"Downloaded: {ages} · features built {built:%d %b %Y %H:%M} UTC")

tab_next, tab_teams, tab_perf, tab_forward, tab_log, tab_about = st.tabs(
    [
        "Next matches",
        "Team ratings",
        "Model performance",
        "Forward test",
        "Prediction log",
        "How it works",
    ]
)

# ---------------------------------------------------------- next matches -- #
with tab_next:
    if preds.empty:
        st.info(
            "No fixtures to predict right now. Refresh the data "
            "(`python -m src.data.pipeline` then `python -m src.features.build`)."
        )
    else:
        preds = preds.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
        preds["label"] = preds["home_team"] + " v " + preds["away_team"]
        preds["when"] = pd.to_datetime(preds["kickoff_utc"]).dt.strftime("%a %d %b %H:%M")
        st.subheader("Each club's next match")
        st.caption(
            "Win/draw/win probabilities. Later fixtures appear once the match before "
            "them is played: their form and rest features depend on its result."
        )

        order = preds["label"].tolist()[::-1]  # first kickoff at the top
        fig = go.Figure()
        for col, name, colour in [
            ("p_home", "Home win", HOME),
            ("p_draw", "Draw", DRAW),
            ("p_away", "Away win", AWAY),
        ]:
            sub = preds.set_index("label").loc[order]
            fig.add_bar(
                y=order,
                x=sub[col],
                name=name,
                orientation="h",
                marker=dict(color=colour, line=dict(color="#ffffff", width=2)),
                text=[f"{v:.0%}" for v in sub[col]],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#ffffff"),
                customdata=sub[["when"]].to_numpy(),
                hovertemplate="%{y}<br>%{customdata[0]} UTC<br>"
                + name
                + ": %{x:.1%}<extra></extra>",
            )
        style(fig, height=70 + 42 * len(preds), barmode="stack", bargap=0.35)
        fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=False)
        fig.update_yaxes(showgrid=False, tickfont=dict(color=INK))
        show(fig)

        with st.expander("Table view"):
            st.dataframe(
                preds[
                    [
                        "when",
                        "home_team",
                        "away_team",
                        "p_home",
                        "p_draw",
                        "p_away",
                        "exp_goals_home",
                        "exp_goals_away",
                        "top_scorelines",
                    ]
                ],
                hide_index=True,
                column_config={
                    "when": "Kickoff (UTC)",
                    "home_team": "Home",
                    "away_team": "Away",
                    "p_home": st.column_config.NumberColumn("Home win", format="percent"),
                    "p_draw": st.column_config.NumberColumn("Draw", format="percent"),
                    "p_away": st.column_config.NumberColumn("Away win", format="percent"),
                    "exp_goals_home": st.column_config.NumberColumn("xG home", format="%.2f"),
                    "exp_goals_away": st.column_config.NumberColumn("xG away", format="%.2f"),
                    "top_scorelines": "Most likely scores",
                },
            )

        st.subheader("Match detail")
        choice = st.selectbox("Match", preds["label"].tolist())
        row = preds[preds["label"] == choice].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{row['home_team']} win", f"{row['p_home']:.0%}")
        c2.metric("Draw", f"{row['p_draw']:.0%}")
        c3.metric(f"{row['away_team']} win", f"{row['p_away']:.0%}")
        c4.metric("Expected goals", f"{row['exp_goals_home']:.2f} – {row['exp_goals_away']:.2f}")
        st.caption(
            f"Elo going in: {row['home_team']} {row['home_elo']:.0f}, "
            f"{row['away_team']} {row['away_elo']:.0f}. Kickoff {row['when']} UTC."
        )

        grid = data.scoreline_grid(artifact, fixtures[fixtures["match_id"] == row["match_id"]])
        heat = go.Figure(
            go.Heatmap(
                z=grid.to_numpy(),
                x=grid.columns,
                y=grid.index,
                colorscale=BLUE_RAMP,
                zmin=0,
                xgap=2,
                ygap=2,
                showscale=False,
                text=[[f"{v:.0%}" if v >= 0.005 else "" for v in r] for r in grid.to_numpy()],
                texttemplate="%{text}",
                textfont=dict(size=12),
                hovertemplate=f"{row['home_team']} %{{y}} – %{{x}} {row['away_team']}"
                "<br>%{z:.1%}<extra></extra>",
            )
        )
        style(heat, height=440)
        heat.update_xaxes(
            title=f"{row['away_team']} goals", side="top", showgrid=False, type="category"
        )
        heat.update_yaxes(
            title=f"{row['home_team']} goals", autorange="reversed", showgrid=False, type="category"
        )
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown("**Scoreline probabilities**")
            show(heat)
            st.caption(
                "The diagonal is a draw. The production model treats each side's goals "
                "as independent Poisson counts."
            )
        with right:
            st.markdown("**Most likely scores**")
            flat = grid.stack().sort_values(ascending=False).head(6)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Score": [
                            f"{row['home_team']} {h} – {a} {row['away_team']}"
                            for h, a in flat.index
                        ],
                        "Probability": flat.to_numpy(),
                    }
                ),
                hide_index=True,
                column_config={
                    "Probability": st.column_config.ProgressColumn(
                        "Probability", format="percent", min_value=0, max_value=float(flat.max())
                    )
                },
            )
            st.caption(
                f"Even the most likely score has only a {flat.iloc[0]:.0%} chance: "
                "football is low-scoring and noisy."
            )

# ------------------------------------------------------------ team ratings -- #
with tab_teams:
    elo = data.current_elo(fixtures)
    st.subheader("Current Elo ratings")
    st.caption(
        "1500 is average. A 100-point gap is worth about a 64% expected score "
        "for the stronger side before home advantage."
    )
    bars = go.Figure(
        go.Bar(
            y=elo["team"][::-1],
            x=elo["elo"][::-1],
            orientation="h",
            marker=dict(color=HOME),
            text=[f"{v:.0f}" for v in elo["elo"][::-1]],
            textposition="outside",
            textfont=dict(color=INK_2),
            hovertemplate="%{y}: %{x:.0f}<extra></extra>",
        )
    )
    style(bars, height=620, bargap=0.3)
    bars.update_xaxes(range=[elo["elo"].min() - 60, elo["elo"].max() + 40], showgrid=False)
    bars.update_yaxes(showgrid=False, tickfont=dict(color=INK))
    show(bars)

    st.subheader("Rating history")
    history = data.elo_history(matches)
    teams = sorted(history["team"].unique())
    default = elo["team"].head(3).tolist()
    picked = st.multiselect("Clubs (up to 4)", teams, default=default, max_selections=4)
    # Colour follows the club: a club keeps its colour while it stays selected.
    slots = st.session_state.setdefault("team_slots", {})
    for team in list(slots):
        if team not in picked:
            del slots[team]
    for team in picked:
        if team not in slots:
            slots[team] = next(i for i in range(4) if i not in slots.values())
    seasons = sorted(history["season"].unique())
    first = st.select_slider("From season", seasons, value=seasons[-min(6, len(seasons))])
    line = go.Figure()
    for team in picked:
        h = history[(history["team"] == team) & (history["season"] >= first)]
        line.add_scatter(
            x=h["match_date"],
            y=h["elo"],
            name=team,
            mode="lines",
            line=dict(color=SERIES[slots[team]], width=2),
            hovertemplate=team + ": %{y:.0f}<extra></extra>",
        )
    style(line, height=420, hovermode="x unified")
    line.update_yaxes(title="Elo (before each match)")
    show(line)

# ------------------------------------------------------- model performance -- #
with tab_perf:
    perf = data.performance_tables()
    st.subheader("How good is it?")
    st.caption(
        "Log loss rewards honest probabilities (lower is better). The one-time test "
        "on 2024-25 and 2025-26 was pre-registered and run once."
    )
    test = perf["test"].set_index("model")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Headline (ensemble), test", f"{test.loc['ensemble', 'log_loss']:.3f}")
    m2.metric("Poisson (production), test", f"{test.loc['poisson', 'log_loss']:.3f}")
    m3.metric("Bookmakers, test", f"{test.loc['market', 'log_loss']:.3f}")
    m4.metric("Always-base-rate, test", f"{test.loc['dummy', 'log_loss']:.3f}")

    labels = {
        "market": "Bookmakers",
        "poisson": "Poisson",
        "ensemble": "Ensemble",
        "logreg_elo_only": "Elo only",
        "logreg": "Logistic regression",
        "xgboost": "XGBoost",
        "dummy": "Base rates",
    }
    oos = perf["oos"].set_index("model")["log_loss"]
    tst = test["log_loss"]
    order = [m for m in tst.sort_values().index if m in labels and m in oos.index][::-1]
    names = [labels[m] for m in order]
    dumb = go.Figure()
    for m, n in zip(order, names):
        dumb.add_scatter(
            x=[oos[m], tst[m]],
            y=[n, n],
            mode="lines",
            showlegend=False,
            line=dict(color=AXIS, width=2),
            hoverinfo="skip",
        )
    dumb.add_scatter(
        x=oos[order],
        y=names,
        mode="markers",
        name="Out-of-sample 2018-24",
        marker=dict(color=SERIES[0], size=11, line=dict(color="#fff", width=2)),
        hovertemplate="%{y}<br>2018-24: %{x:.4f}<extra></extra>",
    )
    dumb.add_scatter(
        x=tst[order],
        y=names,
        mode="markers",
        name="Test 2024-26",
        marker=dict(color=SERIES[1], size=11, line=dict(color="#fff", width=2)),
        hovertemplate="%{y}<br>Test: %{x:.4f}<extra></extra>",
    )
    style(dumb, height=380)
    dumb.update_xaxes(title="log loss (lower is better)")
    dumb.update_yaxes(showgrid=False, tickfont=dict(color=INK))
    st.markdown("**Every model, before and on the test seasons**")
    show(dumb)
    st.caption(
        "All models, bookmakers included, scored about 0.045 worse on 2024-26: fewer "
        "home wins and more draws. The gap to the bookmakers barely moved."
    )

    st.markdown("**Calibration: when it says 60%, does it happen 60% of the time?**")
    rel = perf["reliability"]
    outcomes = [("home_win", "Home win"), ("draw", "Draw"), ("away_win", "Away win")]
    cal = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[t for _, t in outcomes],
        shared_yaxes=True,
        horizontal_spacing=0.05,
    )
    for i, (key, _) in enumerate(outcomes, start=1):
        cal.add_scatter(
            x=[0, 0.85],
            y=[0, 0.85],
            mode="lines",
            row=1,
            col=i,
            line=dict(color=AXIS, width=1, dash="dash"),
            name="Perfect",
            showlegend=i == 1,
            hoverinfo="skip",
        )
        for j, (model, name) in enumerate([("ensemble", "Ensemble"), ("market", "Bookmakers")]):
            r = rel[(rel["model"] == model) & (rel["outcome"] == key)]
            cal.add_scatter(
                x=r["mean_predicted"],
                y=r["observed"],
                mode="lines+markers",
                row=1,
                col=i,
                name=name,
                showlegend=i == 1,
                line=dict(color=SERIES[j], width=2),
                marker=dict(size=8, line=dict(color="#fff", width=2)),
                customdata=r[["n"]].to_numpy(),
                hovertemplate=name + "<br>predicted %{x:.0%}<br>happened %{y:.0%}"
                "<br>%{customdata[0]} matches<extra></extra>",
            )
    style(cal, height=390)
    cal.update_layout(margin=dict(l=10, r=10, t=80, b=10), legend=dict(y=1.16))
    cal.update_xaxes(tickformat=".0%", title="predicted")
    cal.update_yaxes(tickformat=".0%")
    cal.update_yaxes(title="observed", row=1, col=1)
    for a in cal.layout.annotations:
        a.font = dict(color=INK, family=FONT, size=13)
    show(cal)
    st.caption(
        "Out-of-sample seasons 2018-19 to 2023-24, 10 equal-sized bins per outcome. "
        "Draw probabilities stay in a narrow 13-30% band: draws are hard to foresee."
    )

    with st.expander("Table view"):
        st.dataframe(
            perf["test"][["model", "n", "log_loss", "brier", "rps", "accuracy"]].round(4),
            hide_index=True,
        )
        st.dataframe(
            perf["test_by_season"][["model", "season", "log_loss", "accuracy"]].round(4),
            hide_index=True,
        )

# ---------------------------------------------------------- forward test -- #
with tab_forward:
    forward = data.forward_status(matches)
    proto = forward["protocol"]
    st.subheader("2026-27 forward test")
    st.markdown(
        f"Registered **{pd.Timestamp(proto['registered_at_utc']):%d %b %Y}**, before any "
        "2026-27 match was scored. **v1** (production Poisson) against **v2** (v1 + Dixon-Coles "
        f"draw correction, ρ = {proto['models']['poisson_v2']['rho']:.3f}). "
        "v2 replaces v1 at season end only if it is better with a 95% interval below zero."
    )
    done = forward["completed"]
    st.progress(min(done / 380, 1.0), text=f"{done} of 380 matches played")
    if forward["history"] is None:
        st.info(
            "Not scored yet. Run `python -m src.predict.forward_eval` to produce an "
            "interim report. Interim looks are allowed but change nothing."
        )
    else:
        h = forward["history"]
        last = h.iloc[-1]
        f1, f2, f3 = st.columns(3)
        f1.metric("Status", last["status"])
        f2.metric("v2 − v1 log loss", f"{last['v2_minus_v1']:+.4f}")
        f3.metric("95% interval", f"[{last['ci_low']:+.4f}, {last['ci_high']:+.4f}]")
        st.dataframe(h, hide_index=True)

# --------------------------------------------------------- prediction log -- #
with tab_log:
    record = data.prediction_track_record(matches)
    st.subheader("Prediction log")
    st.caption(
        "The last forecast before kickoff for each match and model, with the time it was "
        "made. Earlier forecasts are kept too. Results appear once matches are played."
    )
    if record.empty:
        st.info("No predictions logged yet.")
    else:
        production = record["model"] == data.primary_model_name()
        played = production & record["log_loss"].notna()
        p1, p2 = st.columns(2)
        p1.metric("Matches forecast", record["match_id"].nunique())
        p2.metric(
            "Mean log loss so far",
            f"{record.loc[played, 'log_loss'].mean():.3f}" if played.any() else "–",
            help="Production model only, over forecast matches that have been played.",
        )
        st.dataframe(
            record[
                [
                    "predicted_at_utc",
                    "home_team",
                    "away_team",
                    "p_home",
                    "p_draw",
                    "p_away",
                    "result",
                    "log_loss",
                    "model",
                ]
            ].sort_values("predicted_at_utc", ascending=False),
            hide_index=True,
            column_config={
                "predicted_at_utc": "Predicted at (UTC)",
                "home_team": "Home",
                "away_team": "Away",
                "result": "Result",
                "model": "Model",
                "p_home": st.column_config.NumberColumn("Home win", format="percent"),
                "p_draw": st.column_config.NumberColumn("Draw", format="percent"),
                "p_away": st.column_config.NumberColumn("Away win", format="percent"),
                "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f"),
            },
        )

# ------------------------------------------------------------ how it works -- #
with tab_about:
    st.subheader("How it works")
    st.markdown("""
**Data.** Every Premier League match since 2010-11 from Football-Data.co.uk, with FPL
Core Insights advanced stats from 2024-25. Team names are standardised and conflicts logged.

**No leakage.** A match's features use only results available before its kickoff, and the
code feeds results to the features in time order through a single path. Tests change future
and same-day results and check that no earlier feature moves.

**Features.** Elo ratings (with home advantage and goal-difference scaling), recent form,
goals and shots for and against, venue form, head-to-head, standings, rest days and
season context. Missing data stays missing; it's never filled with zero.

**Model.** Two Poisson regressions predict each side's goals; the probability of every
scoreline follows, and summing them gives win/draw/win. It was the best single model before
the test, and the test results also informed the choice, so 2026-27 is its clean check.

**Honest evaluation.** Bookmaker odds are a benchmark, never a feature. The 2024-26 test
was pre-registered and run once. 2026-27 is a live forward test with a fixed decision rule.

Full details: `docs/` in the repository.
""")
