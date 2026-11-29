#!/usr/bin/env bash
# One-off set-up of the Scotland fire danger forecast on a Raspberry Pi (64-bit Raspberry Pi OS, Bookworm or later).
#
#   bash install.sh <git URL of the code> [path to seed_pack_*.tar.gz]
#
# Example (private GitHub repo over SSH, see deploy/README.md for the deploy key):
#   bash install.sh git@github.com:<you>/fire-danger-forecast.git ~/seed_pack_20261129.tar.gz
#
# What it does (safe to run again):
#   1. installs the few system packages needed (git, Python venv, fonts) and a bigger swap file
#   2. clones the code to ~/sfdrs (CODE) and creates the Python environment in ~/sfdrs/.venv
#   3. creates the data folder ~/sfdrs-data (DATA) and unpacks the seed pack into it (so no history is built here)
#   4. writes ~/.config/sfdrs/sfdrs.env (settings and passwords; only readable by you) and notify_config.json
#   5. installs the systemd timer that runs the forecast every day (deploy/pi/run_daily.sh)
set -euo pipefail

REPO_URL="${1:-}"
SEED="${2:-}"
BRANCH="${SFDRS_BRANCH:-main}"
CODE="${SFDRS_CODE_DIR:-$HOME/sfdrs}"
DATA="${SFDRS_DATA_DIR:-$HOME/sfdrs-data}"
CONF="$HOME/.config/sfdrs"
USER_NAME="$(id -un)"

if [[ -z "$REPO_URL" && ! -d "$CODE/.git" ]]; then
  echo "usage: bash install.sh <git URL> [seed_pack.tar.gz]"; exit 2
fi
if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "⚠ This is not 64-bit ARM ($(uname -m)). Use 64-bit Raspberry Pi OS: the Python packages have no 32-bit builds."
  exit 1
fi

echo "== 1. system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq git python3-venv python3-dev fonts-liberation2 ca-certificates
mem_mb=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
echo "   memory: ${mem_mb} MB"
if [[ -f /etc/dphys-swapfile ]]; then        # Raspberry Pi OS swap: 4 GB, so a heavy day cannot crash the run
  if ! grep -q '^CONF_SWAPSIZE=4096' /etc/dphys-swapfile; then
    sudo sed -i 's/^#\?CONF_SWAPSIZE=.*/CONF_SWAPSIZE=4096/; s/^#\?CONF_MAXSWAP=.*/CONF_MAXSWAP=4096/' /etc/dphys-swapfile
    sudo dphys-swapfile setup && sudo dphys-swapfile swapon || true
  fi
fi

echo "== 2. code ($CODE, branch $BRANCH)"
if [[ ! -d "$CODE/.git" ]]; then
  git clone --branch "$BRANCH" "$REPO_URL" "$CODE"
else
  git -C "$CODE" fetch --quiet origin "$BRANCH" && git -C "$CODE" reset --quiet --hard "origin/$BRANCH"
fi
python3 -m venv "$CODE/.venv"
echo "   Python packages: about 45 packages, 250-300 MB; 5-20 minutes on a Pi (progress bars below)"
"$CODE/.venv/bin/pip" install --progress-bar on --upgrade pip wheel
"$CODE/.venv/bin/pip" install --progress-bar on --only-binary=:all: -r "$CODE/requirements.txt" \
  || { echo "   ⚠ a ready-built package was missing: building from source (can take an hour)";
       "$CODE/.venv/bin/pip" install --progress-bar on -r "$CODE/requirements.txt"; }
echo "   ✓ Python packages installed"
sha256sum "$CODE/requirements.txt" | cut -d' ' -f1 > "$CODE/.venv/requirements.sha256"

echo "== 3. data ($DATA)"
mkdir -p "$DATA/cache" "$DATA/outputs" "$DATA/logs" "$DATA/cartopy"
if [[ -n "$SEED" ]]; then
  echo "   unpacking seed pack $SEED (a minute or two)"
  tar -xzf "$SEED" -C "$DATA" && echo "   ✓ seed pack unpacked"
else
  echo "   ⚠ no seed pack given: the first run will download the whole history from CDS (can take hours)."
fi

echo "== 4. settings ($CONF)"
mkdir -p "$CONF" && chmod 700 "$CONF"
if [[ ! -f "$CONF/sfdrs.env" ]]; then
  cat > "$CONF/sfdrs.env" <<EOF
# Settings for the daily forecast on this Pi. Only you can read this file (chmod 600). Never put it in git.
SFDRS_PROFILE=pi
SFDRS_DATA_DIR=$DATA
SFDRS_CODE_DIR=$CODE
SFDRS_BRANCH=$BRANCH
SFDRS_NOTIFY_CONFIG=$CONF/notify_config.json
CARTOPY_DATA_DIR=$DATA/cartopy
# Copernicus CDS personal access token (ERA5-Land history): https://cds.climate.copernicus.eu/profile
CDS_API_KEY=
# SMTP password for the report e-mail (for Gmail: an app password, not your normal password)
SFDRS_SMTP_PASSWORD=
EOF
  chmod 600 "$CONF/sfdrs.env"
  echo "   wrote $CONF/sfdrs.env  -> EDIT IT: CDS_API_KEY and SFDRS_SMTP_PASSWORD"
fi
if [[ ! -f "$CONF/notify_config.json" ]]; then
  cp "$CODE/deploy/pi/notify_config.pi.json" "$CONF/notify_config.json"
  chmod 600 "$CONF/notify_config.json"
  echo "   wrote $CONF/notify_config.json  -> EDIT IT: e-mail addresses and SMTP server"
fi

echo "== 5. daily timer"
for u in sfdrs-forecast.service sfdrs-forecast.timer; do
  sed "s#__USER__#$USER_NAME#g; s#__CODE__#$CODE#g; s#__CONF__#$CONF#g" "$CODE/deploy/pi/$u" | sudo tee "/etc/systemd/system/$u" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable --now sfdrs-forecast.timer
systemctl list-timers sfdrs-forecast.timer --no-pager || true

cat <<EOF

✓ Installed. Next:
  1. nano $CONF/sfdrs.env            (CDS key, SMTP password)
  2. nano $CONF/notify_config.json   (e-mail addresses)
  3. Check everything:  $CODE/.venv/bin/python $CODE/deploy/check_install.py
  4. First run now (optional):  sudo systemctl start sfdrs-forecast.service ; journalctl -u sfdrs-forecast -f
The forecast then runs by itself every day (10:45 UTC, retry 14:15 UTC) and pulls code updates from git first.
EOF
