"""Team name normalization.

Canonical names are Football-Data.co.uk's spellings (e.g. ``Man United``,
``Nott'm Forest``): it is the primary source and has the longest history.

FPL Core Insights identifies clubs by ``code`` in its match files. The FPL
``code`` is stable across seasons (Arsenal is always 3) while the per-season
``id`` changes, so we map ``code`` -> canonical name. Unknown names or codes
raise an error instead of silently creating a new "team".
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

# Every club that has played in the Premier League in the configured seasons,
# plus clubs seen in the optional Kaggle data (from 2000/01).
CANONICAL_TEAMS: frozenset[str] = frozenset(
    {
        "Arsenal",
        "Aston Villa",
        "Birmingham",
        "Blackburn",
        "Blackpool",
        "Bolton",
        "Bournemouth",
        "Bradford",
        "Brentford",
        "Brighton",
        "Burnley",
        "Cardiff",
        "Charlton",
        "Chelsea",
        "Coventry",
        "Crystal Palace",
        "Derby",
        "Everton",
        "Fulham",
        "Huddersfield",
        "Hull",
        "Ipswich",
        "Leeds",
        "Leicester",
        "Liverpool",
        "Luton",
        "Man City",
        "Man United",
        "Middlesbrough",
        "Newcastle",
        "Norwich",
        "Nott'm Forest",
        "Portsmouth",
        "QPR",
        "Reading",
        "Sheffield United",
        "Southampton",
        "Stoke",
        "Sunderland",
        "Swansea",
        "Tottenham",
        "Watford",
        "West Brom",
        "West Ham",
        "Wigan",
        "Wolves",
    }
)

# Alternative spellings seen in other sources -> canonical name.
ALIASES: dict[str, str] = {
    "Man Utd": "Man United",
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Spurs": "Tottenham",
    "Tottenham Hotspur": "Tottenham",
    "Nottingham Forest": "Nott'm Forest",
    "Wolverhampton Wanderers": "Wolves",
    "AFC Bournemouth": "Bournemouth",
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Newcastle United": "Newcastle",
    "West Ham United": "West Ham",
    "Leeds United": "Leeds",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Hull City": "Hull",
    "Coventry City": "Coventry",
    "Sheffield Utd": "Sheffield United",
}

# FPL team ``code`` -> canonical name, checked against FPL teams.csv files.
FPL_CODE_TO_TEAM: dict[int, str] = {
    1: "Man United",
    2: "Leeds",
    3: "Arsenal",
    4: "Newcastle",
    6: "Tottenham",
    7: "Aston Villa",
    8: "Chelsea",
    9: "Coventry",
    11: "Everton",
    13: "Leicester",
    14: "Liverpool",
    17: "Nott'm Forest",
    20: "Southampton",
    21: "West Ham",
    31: "Crystal Palace",
    36: "Brighton",
    39: "Wolves",
    40: "Ipswich",
    43: "Man City",
    54: "Fulham",
    56: "Sunderland",
    88: "Hull",
    90: "Burnley",
    91: "Bournemouth",
    94: "Brentford",
}


class UnknownTeamError(ValueError):
    """Raised when a team name or code has no known canonical mapping."""


def normalize_team_name(name: str) -> str:
    """Return the canonical name for ``name`` or raise ``UnknownTeamError``."""
    cleaned = " ".join(str(name).split())
    if cleaned in CANONICAL_TEAMS:
        return cleaned
    if cleaned in ALIASES:
        return ALIASES[cleaned]
    raise UnknownTeamError(f"Unknown team name: {name!r}. Add it to ALIASES.")


def normalize_team_series(names: pd.Series) -> pd.Series:
    """Vectorised ``normalize_team_name``; reports every unknown name at once."""
    unique = names.dropna().unique()
    mapping: dict[str, str] = {}
    unknown: list[str] = []
    for name in unique:
        try:
            mapping[name] = normalize_team_name(name)
        except UnknownTeamError:
            unknown.append(name)
    if unknown:
        raise UnknownTeamError(f"Unknown team names: {sorted(unknown)}")
    return names.map(mapping)


def fpl_code_to_team(codes: pd.Series) -> pd.Series:
    """Map FPL team codes to canonical names; raises on unknown codes."""
    as_int = codes.astype("Int64")
    unknown = sorted(set(as_int.dropna()) - set(FPL_CODE_TO_TEAM))
    if unknown:
        raise UnknownTeamError(f"Unknown FPL team codes: {unknown}")
    return as_int.map(FPL_CODE_TO_TEAM)


def validate_fpl_teams_file(teams: pd.DataFrame) -> None:
    """Check an FPL teams.csv against the code mapping.

    The FPL ``name`` (and ``fotmob_name`` when present) must normalize to the
    same canonical team that ``FPL_CODE_TO_TEAM`` assigns to that code.
    """
    problems: list[str] = []
    name_cols: Iterable[str] = [c for c in ("name", "fotmob_name") if c in teams]
    for row in teams.itertuples(index=False):
        code = int(row.code)
        expected = FPL_CODE_TO_TEAM.get(code)
        if expected is None:
            problems.append(f"code {code} ({row.name}) is not mapped")
            continue
        for col in name_cols:
            value = getattr(row, col)
            if pd.isna(value):
                continue
            try:
                actual = normalize_team_name(value)
            except UnknownTeamError:
                problems.append(f"code {code}: unknown {col} {value!r}")
                continue
            if actual != expected:
                problems.append(f"code {code}: {col} {value!r} -> {actual}, expected {expected}")
    if problems:
        raise UnknownTeamError("FPL teams file mismatch: " + "; ".join(problems))
