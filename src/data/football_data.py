"""Load and standardize Football-Data.co.uk season files.

Handles the quirks found in the raw files:
* dates are ``dd/mm/yy`` in some seasons and ``dd/mm/yyyy`` in others;
* kickoff ``Time`` only exists from 2019/20 and is UK local time;
* trailing blank rows (e.g. 2014/15);
* betting-odds columns change between seasons (the market average is
  ``BbAv*`` up to 2018/19 and ``Avg*`` afterwards).
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import load_config, season_label, season_start_years
from src.data.download import football_data_path
from src.data.teams import normalize_team_series

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}

# Football-Data column -> standardized column, for columns kept as-is.
COLUMN_MAP: dict[str, str] = {
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
    "HTHG": "ht_home_goals",
    "HTAG": "ht_away_goals",
    "HTR": "ht_result",
    "Referee": "referee",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_on_target",
    "AST": "away_shots_on_target",
    "HF": "home_fouls",
    "AF": "away_fouls",
    "HC": "home_corners",
    "AC": "away_corners",
    "HY": "home_yellow_cards",
    "AY": "away_yellow_cards",
    "HR": "home_red_cards",
    "AR": "away_red_cards",
    "B365H": "odds_b365_home",
    "B365D": "odds_b365_draw",
    "B365A": "odds_b365_away",
}

# Market-average pre-match odds: the column family changed in 2019/20.
AVG_ODDS_SOURCES: list[tuple[str, str, str]] = [
    ("AvgH", "AvgD", "AvgA"),  # 2019/20 onwards (Football-Data's own average)
    ("BbAvH", "BbAvD", "BbAvA"),  # up to 2018/19 (BetBrain average)
]

INTEGER_COLUMNS = [
    "home_goals",
    "away_goals",
    "ht_home_goals",
    "ht_away_goals",
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "home_fouls",
    "away_fouls",
    "home_corners",
    "away_corners",
    "home_yellow_cards",
    "away_yellow_cards",
    "home_red_cards",
    "away_red_cards",
]


def parse_dates(dates: pd.Series) -> pd.Series:
    """Parse ``dd/mm/yy`` and ``dd/mm/yyyy`` strings into ``datetime64``.

    Each format is parsed explicitly; anything matching neither becomes NaT
    and is reported, rather than letting pandas guess (which can silently
    swap day and month).
    """
    text = dates.astype("string").str.strip()
    short = pd.to_datetime(text, format="%d/%m/%y", errors="coerce")
    long = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    parsed = long.fillna(short)
    bad = parsed.isna() & text.notna()
    if bad.any():
        raise ValueError(f"Unparseable dates: {text[bad].unique()[:5].tolist()}")
    return parsed


def uk_local_to_utc(dates: pd.Series, times: pd.Series) -> pd.Series:
    """Combine a UK-local date and ``HH:MM`` time into a UTC timestamp.

    Missing times give NaT. Europe/London switches between GMT (UTC+0) and
    BST (UTC+1), so the offset depends on the date.
    """
    tz = load_config()["football_data"]["source_timezone"]
    text = dates.dt.strftime("%Y-%m-%d") + " " + times.astype("string").str.strip()
    local = pd.to_datetime(text, format="%Y-%m-%d %H:%M", errors="coerce")
    return local.dt.tz_localize(tz, ambiguous="raise", nonexistent="raise").dt.tz_convert("UTC")


def read_raw_season(start_year: int) -> pd.DataFrame:
    """Read one raw season file and drop rows that are entirely blank."""
    path = football_data_path(start_year)
    try:
        raw = pd.read_csv(path)
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="latin-1")
    raw = raw.dropna(how="all")
    # Some files have trailing rows with only commas or no teams.
    raw = raw[raw["HomeTeam"].notna() & raw["AwayTeam"].notna()]
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name} is missing required columns {sorted(missing)}")
    return raw


def standardize_season(raw: pd.DataFrame, start_year: int) -> pd.DataFrame:
    """Convert one raw Football-Data season to the standardized schema."""
    divisions = set(raw["Div"].unique())
    if divisions != {"E0"}:
        raise ValueError(f"{season_label(start_year)}: unexpected divisions {divisions}")

    out = pd.DataFrame(index=raw.index)
    out["season"] = season_label(start_year)
    out["season_start_year"] = start_year
    out["match_date"] = parse_dates(raw["Date"])
    if "Time" in raw:
        out["kickoff_utc"] = uk_local_to_utc(out["match_date"], raw["Time"])
    else:
        out["kickoff_utc"] = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[us, UTC]")
    out["home_team"] = normalize_team_series(raw["HomeTeam"])
    out["away_team"] = normalize_team_series(raw["AwayTeam"])

    for source, target in COLUMN_MAP.items():
        out[target] = raw[source] if source in raw else pd.NA

    for cols in AVG_ODDS_SOURCES:
        if all(c in raw for c in cols):
            out["odds_avg_home"], out["odds_avg_draw"], out["odds_avg_away"] = (
                raw[c] for c in cols
            )
            out["odds_avg_source"] = cols[0][:-1]  # "Avg" or "BbAv"
            break
    else:
        for side in ("home", "draw", "away"):
            out[f"odds_avg_{side}"] = pd.NA
        out["odds_avg_source"] = pd.NA

    for col in INTEGER_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in [c for c in out if c.startswith("odds_") and c != "odds_avg_source"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
    out["result_source"] = "football_data"
    return out.reset_index(drop=True)


def validate_results(df: pd.DataFrame) -> None:
    """Check that goals and the H/D/A result agree for every completed match."""
    played = df["home_goals"].notna() & df["away_goals"].notna()
    diff = df.loc[played, "home_goals"] - df.loc[played, "away_goals"]
    expected = pd.Series("D", index=diff.index).mask(diff > 0, "H").mask(diff < 0, "A")
    mismatch = expected != df.loc[played, "result"]
    if mismatch.any():
        rows = df.loc[mismatch[mismatch].index, ["season", "home_team", "away_team", "result"]]
        raise ValueError(f"Result does not match goals:\n{rows}")
    if (df.loc[played, ["home_goals", "away_goals"]] < 0).any().any():
        raise ValueError("Negative goal counts found")


def load_football_data() -> pd.DataFrame:
    """Load, standardize and validate every configured season."""
    frames = []
    for year in season_start_years():
        path = football_data_path(year)
        if not path.exists():
            logger.warning("Missing raw file %s; skipping season", path.name)
            continue
        season = standardize_season(read_raw_season(year), year)
        frames.append(season)
        logger.info("football-data %s: %d matches", season_label(year), len(season))
    df = pd.concat(frames, ignore_index=True)
    validate_results(df)
    return df
