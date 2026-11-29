# Running the forecast on a Raspberry Pi (SFDRS v0.1)

The Pi runs the forecast every day, e-mails the result (interactive page attached), tidies its own disk, and picks up any
code change you push to git. You never log in to the Pi to change code.

```
 your Mac (or any computer)                      GitHub (private repo)                 Raspberry Pi
 edit code in forecast/  ──git push──►           main branch            ◄──git fetch── run_daily.sh (10:45 UTC, 14:15 retry)
                                                                                        │ update code (+ packages if needed)
                                                                                        │ run_forecast.py  (ECMWF, UKV 2 km, EFFIS)
                                                                                        │ e-mail: summary + page (zip) + day 0 image
                                                                                        │ retention: delete old files, keep ≥ 5 GB free
                                                                                        └ if a new commit fails: roll back, run, tell you
```

## What you need
- **Raspberry Pi 4B or 5 with 8 GB RAM** (4 GB may work with the swap file the installer sets up, but it will be slow),
  **64-bit Raspberry Pi OS** (Bookworm or later), and a **64 GB or larger SSD or good SD card**. Steady-state use is about 3-4 GB.
- A GitHub account (free private repo), your CDS token, and an e-mail account that can send by SMTP (see below).

## 1. Put the code in git (once, on the Mac)
In Terminal, in the `forecast` folder:
```
cd "…/SFDRS - prototype/forecast"
git init -b main
git add .
git commit -m "SFDRS forecast v0.1.0"
```
`.gitignore` keeps out caches, outputs, `cds_key.txt`, `notify_config.json` and `config_local.py`, so no data or passwords
reach GitHub. Then on github.com create a **private** repository (e.g. `fire-danger-forecast`, no README), and:
```
git remote add origin git@github.com:<you>/fire-danger-forecast.git
git push -u origin main
```
OneDrive and git: this works, but OneDrive sometimes syncs `.git` files half-way. Commit and push from one Mac only. If it
ever misbehaves, `git clone` the repo to a folder outside OneDrive and work there (the hindcast and calibration expect the
code in `SFDRS - prototype/forecast`, so keep that copy for them).

**Day-to-day:** change code on any computer, `git commit`, `git push`. The Pi uses it from its next run. Test big changes on
the Mac first (`python3 run_forecast.py --date <a recent day>`). Work on a separate branch if you do not want the Pi to
pick something up yet; the Pi follows `main` (change `SFDRS_BRANCH` in its settings to follow another branch).

## 2. Seed pack: so the Pi never builds the weather history (on the Mac)
The forecast needs weather history back to 1 March (DMC and DC) and the Scottish VPD brake file. The Mac already has
them. Pack them:
```
python3 deploy/make_seed_pack.py            # -> seed_pack_<date>.tar.gz (about 100-400 MB)
scp seed_pack_*.tar.gz <user>@<pi>.local:~
```
After that the Pi only downloads the new days (a few MB a day). If the Pi has been off for a long time, or a new season
starts, nothing needs doing: it fetches what is missing by itself. Make a new seed pack only for a new Pi.

## 3. Install on the Pi (once)
Give the Pi read access to the private repo with a deploy key:
```
ssh-keygen -t ed25519 -f ~/.ssh/sfdrs_deploy -N "" -C "sfdrs pi"
cat ~/.ssh/sfdrs_deploy.pub        # GitHub: the REPOSITORY's Settings > Deploy keys > Add (leave write access off)
printf 'Host github.com\n  IdentityFile ~/.ssh/sfdrs_deploy\n  IdentitiesOnly yes\n' >> ~/.ssh/config
chmod 600 ~/.ssh/config
ssh -T git@github.com              # expect: "Hi <you>/fire-danger-forecast! You've successfully authenticated"
git clone git@github.com:<you>/fire-danger-forecast.git ~/sfdrs
bash ~/sfdrs/deploy/pi/install.sh git@github.com:<you>/fire-danger-forecast.git ~/seed_pack_<date>.tar.gz
```
Then edit the two settings files it created (they are not in git):
- `~/.config/sfdrs/sfdrs.env`: `CDS_API_KEY` and `SFDRS_SMTP_PASSWORD`. (The deploy key is picked up from `~/.ssh/config`, also by the daily timer.)
- `~/.config/sfdrs/notify_config.json`: SMTP server, sender, recipients (comma-separated).

Check, send a test e-mail, then do a first run and watch it:
```
~/sfdrs/.venv/bin/python ~/sfdrs/deploy/check_install.py --email
sudo systemctl start sfdrs-forecast.service
journalctl -u sfdrs-forecast -f            # or: tail -f ~/sfdrs-data/logs/forecast_$(date -u +%F).log
```

## E-mail
- **Gmail:** turn on 2-step verification, create an *app password* (Google account > Security > App passwords), use
  `smtp.gmail.com`, port 587, `"ssl": false`. Put the app password in `SFDRS_SMTP_PASSWORD`. A dedicated Gmail account for
  the Pi is simplest.
- **University mail (Microsoft 365):** basic SMTP sign-in is often switched off; ask IT for an SMTP relay or use Gmail.
- The report contains a table (share of Scotland at or beyond each calibrated threshold, per day, ECMWF and UKV), the
  interactive page **zipped** (some mail servers block `.html` attachments) and the day 0 image. Settings in `config.py`:
  `REPORT_ATTACH_HTML`, `REPORT_ATTACH_DAYS`, `REPORT_MAX_MB`.
- A failed run, a stall of 2 hours, or a rollback (below) also sends an e-mail.

## Schedule
`sfdrs-forecast.timer` runs at **10:45 UTC**: by then today's ECMWF 00 UTC run (0.1°) and the Met Office UKV 03 UTC run are
normally published. If ECMWF is late, the run stops quietly and the **14:15 UTC** attempt tries again; that one uses the
newest run there is. A day that already worked is not run twice. If the Pi was off, it runs when it comes back on.
Change the times in `deploy/pi/sfdrs-forecast.timer` (push it, then on the Pi:
`sudo bash ~/sfdrs/deploy/pi/install.sh` again to reinstall the timer).

## Automatic updates and rollback
Before every run the Pi does `git fetch` and moves to the latest commit of its branch (local code edits on the Pi are
discarded; put machine-only settings in `~/sfdrs/config_local.py`, which git ignores). If `requirements.txt` changed it
updates the Python packages. If the forecast then fails, it goes back to the last commit that produced a forecast, runs
again, and e-mails you that it used the previous code. It tries the new code again the next day.

## Data retention (the Pi tidies up after every run)
Set in `config.py` under the Pi profile (`SFDRS_PROFILE=pi`):

| What | Kept | About |
|---|---|---|
| `outputs/<date>/` page, day images | 30 days | 8 MB a day |
| `outputs/<date>/` grids files (UKV 2 km + ECMWF) | 14 days | 70 MB a day |
| `outputs/<date>/summary_*.csv` | for ever | tiny: the record of what was forecast |
| ECMWF IFS runs, EFFIS maps | 10 days | small |
| ERA5-Land months | 3 months, **never** a month the current history still needs | 25 MB a month |
| Met Office UKV processed | 7 days | 27 MB a day |
| Met Office UKV raw files | 48 hours | 0.2 GB a day |
| Logs | 60 days | small |
| **Emergency brake** | if less than **5 GB** is free, the oldest outputs, then caches, go first (never the last 3 runs, summaries or needed history) | |

See what would go: `~/sfdrs/.venv/bin/python ~/sfdrs/retention.py` (dry run). The Mac keeps its old settings (report only).

## Day-to-day commands on the Pi
```
systemctl list-timers sfdrs-forecast.timer          # when it runs next
bash ~/sfdrs/deploy/pi/run_daily.sh --force          # run now (even if today is done)
ls ~/sfdrs-data/outputs/                             # results
~/sfdrs/.venv/bin/python ~/sfdrs/notify.py --test-report 2026-11-29   # re-send a day's e-mail
```

## Low-memory mode and memory cap (branch `low-memory`)
- `LOW_MEMORY = True` in `config.py`: the history months are opened from disk and copied one at a time into a single float32 array (loading peak about 0.9 GB instead of 2.8 GB for a March–November history); the weather series is kept in float32 and turned into daily values a month at a time
  (identical results), and the 2 km UKV step interpolates the history to 2 km as daily values instead of hourly (about
  12-24x less memory per band; 2 km FFMC moves by at most ~0.1, GSI by ~0.02 in tests). Forecast days are unchanged.
- The systemd service caps memory (`MemoryHigh=75%`, `MemoryMax=85%`, `MemorySwapMax=512M` (little swap: an SD card that swaps hard freezes the Pi)); a run started by hand gets the
  same cap through `systemd-run --user --scope` where available. A run that hits the cap is stopped (exit 137), reported
  by e-mail and not retried, so the Pi stays reachable instead of freezing.
- To try the branch on the Pi: set `SFDRS_BRANCH=low-memory` in `~/.config/sfdrs/sfdrs.env`, then
  `bash ~/sfdrs/deploy/pi/run_daily.sh --force`. To install the memory cap on the timer:
  `sudo cp ~/sfdrs/deploy/pi/sfdrs-forecast.service /etc/systemd/system/` and fix its `__USER__`, `__CODE__`, `__CONF__`
  placeholders, or simply re-run `install.sh` (safe to repeat). Set `SFDRS_BRANCH=main` again to go back.

## Known limits of v0.1 (check on the first Pi runs)
- **Not yet run on a Pi.** The packages are confirmed to have ready-built 64-bit ARM wheels, and the scripts were tested
  on a PC. Expect the first run to take 30-60 minutes (the 2 km calculation). The Pi profile uses 1 process and 64
  latitude bands to keep memory down.
- The history goes back to 1 March, so runs late in the season are the heaviest. If the Pi struggles, the next step is to
  compute the history once at 0.1° and carry the index values forward day to day (planned for a later version).
- ERA5-Land comes from CDS every day (only new days). If CDS is slow or down, the run fills the gap from ECMWF analyses.
