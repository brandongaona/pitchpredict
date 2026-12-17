from pathlib import Path
import requests
import pandas as pd
from io import BytesIO

BASE_URL = "https://www.football-data.co.uk/mmz4281"

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "football_data"
)

DATA_DIR.mkdir(parents=True, exist_ok=True)

for year in range(2010, 2027):

    season = f"{year % 100:02d}{(year + 1) % 100:02d}"
    url = f"{BASE_URL}/{season}/E0.csv"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        df = pd.read_csv(BytesIO(response.content))

        required = {
            "Date", "HomeTeam", "AwayTeam",
            "FTHG", "FTAG", "FTR"
        }

        if not required.issubset(df.columns):
            raise ValueError("Unexpected CSV schema")

        df["Season"] = f"{year}-{year + 1}"

        path = DATA_DIR / f"EPL_{year}_{year + 1}.csv"

        df.to_csv(path, index=False)

        print(f"Downloaded {season}: {len(df)} rows")

    except Exception as exc:
        print(f"Failed to download {season}: {exc}")