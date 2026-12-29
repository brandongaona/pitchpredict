# Deployment and automation (Phase 7)

## What runs where

| Part | Status | Needs from the owner |
|---|---|---|
| Automated tests (`ci.yml`) | Starts with the first push | Nothing |
| Frozen model check (`frozen-models.yml`) | Started by hand in the Actions tab | Nothing |
| Scheduled forecasts (`predict.yml`) | **Off** | Two secrets and one variable (below) |
| Docker image | Built and run locally | Nothing |
| Public dashboard | **Not deployed yet**. A small server was chosen on 27 December 2026 | Follow the server steps below |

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

## Putting the dashboard on a small server

A small server was chosen because data and models stay on private storage and forecasts survive restarts. Streamlit Community Cloud is free, but its storage is wiped on restart, so it would have to refit the models each time.

**What to rent:** Ubuntu 24.04, 1 CPU and **2 GB of memory**, with about 10 GB of free disk. Setup was tested with a limit of 1 GB and one CPU and peaked at 464 MB. The extra memory leaves room for the system, the dashboard and image builds.

**Before you start:** push the repository, and add your SSH key when creating the server. In the provider's firewall, allow only ports 22, 80 and 443.

**Free option:** Oracle Cloud's Always Free tier. Create the server with the steps in [Oracle Cloud Always Free](#oracle-cloud-always-free), then continue with step 2 below.

### 1. Install Docker and get the code

```bash
curl -fsSL https://get.docker.com | sh
git clone https://github.com/brandongaona/pitchpredict.git
cd pitchpredict
```

### 2. Choose the address

With your own domain, point its DNS "A" record at the server first. Without one, use the server's IP address with dashes, followed by `.sslip.io`:

```bash
echo "SITE_ADDRESS=203-0-113-10.sslip.io" > .env
```

### 3. Build the data and models, then start

```bash
docker compose run --rm setup
docker compose --profile public up -d
```

`setup` must end with `Restored and verified` and four model names. Then open `https://` followed by your address. The certificate is created automatically and can take a minute.

### 4. Schedule the daily refresh

Run it once by hand:

```bash
bash scripts/server_refresh.sh
```

Then run `crontab -e` and add this line (09:17 in the server's time zone, normally UTC):

```
17 9 * * * bash $HOME/pitchpredict/scripts/server_refresh.sh >> $HOME/pitchpredict/refresh.log 2>&1
```

Nobody is emailed if it fails. The dashboard shows a warning, and `refresh.log` has the reason.

### Looking after it

- **Backups:** each run saves the forecast records to `backups/` on the server. Copy them to your own computer now and then, because a backup on the same machine doesn't survive losing it:

  ```powershell
  scp "USER@SERVER:pitchpredict/backups/*.tar.gz" .
  ```

- **Restore a backup** on a new server, before the first refresh:

  ```bash
  docker compose run --rm -T refresh tar xz -C reports/predictions < backups/FILE.tar.gz
  ```

- **Update the code:**

  ```bash
  git pull && docker compose build && docker compose --profile public up -d
  ```

- **Never run** `docker compose down -v`: the `-v` deletes the data, the models and every forecast record.
- **Use one scheduler.** Leave the GitHub forecast workflow off, or there will be two separate sets of records.

### Oracle Cloud Always Free

[Oracle's limits](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm), read on 29 December 2026: 2 ARM processors and 12 GB of memory in total, or two small AMD servers with 1 GB each, plus 200 GB of disk.

**First, check ARM.** Oracle's larger free servers use ARM processors. In the repository's **Actions** tab, run **Frozen model check** and wait for the `ubuntu-24.04-arm` job to pass. If it fails, don't use an ARM server: use the AMD one described below.

1. **Sign up** at oracle.com/cloud/free. A payment card is needed to verify identity. Choose the home region carefully: free servers can only be created there.
2. **Create the server:** Compute > Instances > Create instance.
   - Image: Ubuntu 24.04
   - Shape: Ampere, `VM.Standard.A1.Flex`, **1 OCPU and 2 GB of memory**
   - Networking: a new public subnet, with a public IPv4 address
   - SSH keys: download the private key and keep it safe
   - Boot volume: leave the default size
3. **Open the web ports:** in the subnet's security list, add two ingress rules with source `0.0.0.0/0` and protocol TCP, for destination ports 80 and 443. Port 22 is already open.
4. **Connect** from PowerShell, with your own key path and IP address:

   ```powershell
   ssh -i $HOME\Downloads\KEY.key ubuntu@203.0.113.10
   ```

5. **Install Docker and get the code:**

   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker ubuntu
   exit
   ```

   Connect again, so the new permission applies, then:

   ```bash
   git clone https://github.com/brandongaona/pitchpredict.git
   cd pitchpredict
   ```

6. Continue with [step 2 above](#2-choose-the-address).

If the site doesn't load, Ubuntu's own firewall on Oracle images may be blocking it:

```bash
sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT
sudo netfilter-persistent save
```

**Known problems**

- **"Out of host capacity":** the region has no free ARM servers at the moment. Try another availability domain or try later. Otherwise use `VM.Standard.E2.1.Micro` (AMD, 1 GB), the processor type already tested. Add swap before building:

  ```bash
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
  ```

- **Idle servers can be reclaimed.** Oracle may take back a free server if, over 7 days, processor and network use are both under 20% and, on ARM, memory use is too. This project barely uses the processor, so memory is what matters. A 2 GB server is more likely to stay above 20% than a 12 GB one, but that isn't guaranteed. Copy the backups to your own computer.
- **Limits can change.** Copied backups and this guide are enough to move to another server.

### Still for the owner to decide

1. **Data terms.** FPL Core Insights has no license file, so its raw files must not be published. The dashboard shows only derived numbers. Football-Data asks to be credited. Check both sources' terms before sharing the address.
2. **Interim scores.** The image leaves out the v1-against-v2 comparison, but the Prediction log tab still shows v1's running average.
