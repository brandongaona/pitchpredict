# Deployment and automation (Phase 7)

## What runs where

| Part | Status | Needs from the owner |
|---|---|---|
| Automated tests (`ci.yml`) | Starts with the first push | Nothing |
| Frozen model check (`frozen-models.yml`) | Started by hand in the Actions tab | Nothing |
| Scheduled forecasts (`predict.yml`) | **Off** | Two secrets and one variable (below) |
| Docker image | Built and run locally | Nothing |
| Public dashboard | **Not deployed** | A hosting decision (below) |

## Forecast records

Each run that makes a new forecast writes one file, `reports/predictions/records/<UTC time>.csv`. Files are never edited, and a file that exists can't be overwritten.

| Field | Meaning |
|---|---|
| `match_id`, `kickoff_utc` | The fixture, and its kickoff time as known when predicted |
| `predicted_at_utc` | When the forecast was made: always before kickoff |
| `information_cutoff_utc` | When the newest source file was downloaded. Nothing later can have influenced the forecast |
| `model`, `model_sha256` | The model and its registered version |
| `model_file_sha256` | The file actually used. It differs from `model_sha256` for a restored model |
| `feature_config` | Changes if any feature setting or the feature list changes |
| `input_hash` | The exact numbers the model read |
| `p_away`, `p_draw`, `p_home`, `exp_goals_*`, `top_scorelines` | The forecast |
| `source_fingerprint`, `football_data_*`, `fpl_*`, `latest_result_date` | Which data was used, and when it was downloaded |

- **Repeat runs:** a forecast is saved only if its kickoff, model, settings or inputs differ from that match's latest record.
- **Postponed matches:** a new date gives a new forecast, and the old one stays. A match with no date is reported, not predicted. If a past match has no result, its two clubs aren't predicted until it is resolved.
- **Forward test:** the registered rule doesn't use these records. It scores every completed match by re-running the frozen models with information available at kickoff.

## When the refresh refuses to run

`python -m src.predict.refresh` stops with exit code 1, writes no forecast and keeps the last good tables if:

- a required source file can't be downloaded, or the site returns an error page
- current-season files are more than 24 hours old
- a season doesn't have exactly 380 matches and 20 clubs
- a result that was known before has disappeared, or a result is dated in the future
- more than 2 past fixtures still have no result after 72 hours
- a model file is missing or its hash is wrong

The limits are in `config.yaml` under `production.refresh`. The reason is written to `reports/predictions/last_refresh.json` and shown on the dashboard.

## Turning on scheduled forecasts

The workflow runs daily at 09:17 UTC. It stores forecasts on a separate branch, `prediction-records`, so it never touches `main`. That branch holds forecasts, the download manifest and the run status: no raw data and no models.

The two frozen model files are supplied as encrypted secrets, because refitting them in a scheduled job would amount to automatic training. Their hashes are still checked.

1. Copy the first model to the clipboard:

   ```powershell
   [Convert]::ToBase64String([IO.File]::ReadAllBytes("$PWD\models\production\poisson_v1.joblib")) | Set-Clipboard
   ```

2. On GitHub, open **Settings > Secrets and variables > Actions > New repository secret**. Name it `POISSON_V1_B64` and paste.
3. Repeat with `poisson_v2.joblib` and the name `POISSON_V2_B64`.
4. On the **Variables** tab, add `ENABLE_FORECASTS` with the value `true`.
5. In the **Actions** tab, run **Scheduled forecasts** once by hand and check that the `prediction-records` branch appears.

To see those forecasts in a local dashboard:

```powershell
git fetch origin prediction-records
```

```powershell
git archive -o records.zip origin/prediction-records records
```

```powershell
Expand-Archive records.zip reports\predictions -Force
```

GitHub may start scheduled jobs late, and it pauses them in public repositories after 60 days without activity.

## Hosting the dashboard: decisions for the owner

| Option | Cost | Fits the rules? |
|---|---|---|
| **A. Small server running this Docker setup (recommended)** | A few dollars a month | Yes. Data and models stay on a private volume, and a daily job runs `refresh` |
| B. Streamlit Community Cloud | Free | Not as is. Storage is wiped on restart, so it would have to download data and refit models at startup |
| C. Local only | Free | Yes, but nobody else can see it |

For option A, on the server:

```bash
docker compose run --rm setup
docker compose up -d dashboard
# crontab: daily refresh
17 9 * * * cd /path/to/pitchpredict && docker compose run --rm refresh
```

The dashboard listens on `127.0.0.1` only. Put a reverse proxy with HTTPS in front of it before making it public.

**Run one scheduler, not two.** With option A, let the server refresh and leave the GitHub workflow off. Otherwise there are two separate sets of records. Back up the `predictions` volume, which can't be recreated.

Needs the owner's approval:

1. Which hosting option to use, and paying for it.
2. Turning on scheduled forecasts and storing the two model files as GitHub secrets.
3. **Data licensing.** FPL Core Insights has no license file, so its raw files must not be published. The dashboard shows only derived numbers. Football-Data asks to be credited. Check both sources' terms before a public launch.
4. Whether the public dashboard may show interim forward-test scores. The Docker image leaves out the v1-against-v2 comparison, but the Prediction log tab still shows v1's running average.
