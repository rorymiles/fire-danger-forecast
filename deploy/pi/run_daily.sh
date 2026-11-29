#!/usr/bin/env bash
# Daily forecast on the Raspberry Pi. Started by sfdrs-forecast.timer (10:45 UTC, retry 14:15 UTC); safe to run by hand:
#     bash ~/sfdrs/deploy/pi/run_daily.sh            (add --force to run even if today's forecast is already done)
#
#  1. Skip if today's forecast has already been made and e-mailed.
#  2. Update the code from git (the branch in SFDRS_BRANCH). Settings and passwords are NOT in git, so they survive.
#     If requirements.txt changed, the Python packages are updated too.
#  3. Run the forecast. The first attempt of the day waits for today's ECMWF run (exit 75 = "not out yet, try later");
#     the last attempt (after 14:00 UTC) takes the newest run there is.
#  4. If a run fails straight after a code update, roll back to the last commit that worked, run again, and say so.
# The forecast itself e-mails the report (or a failure message); the log is in $SFDRS_DATA_DIR/logs/.
set -uo pipefail

ENV_FILE="${SFDRS_ENV_FILE:-$HOME/.config/sfdrs/sfdrs.env}"
if [[ -z "${SFDRS_DATA_DIR:-}" && -f "$ENV_FILE" ]]; then        # by hand: read the same settings systemd uses
  while IFS='=' read -r k v; do
    [[ -z "$k" || "$k" == \#* ]] && continue
    v="${v%\"}"; v="${v#\"}"; export "$k=$v"
  done < "$ENV_FILE"
fi
CODE="${SFDRS_CODE_DIR:-$HOME/sfdrs}"
DATA="${SFDRS_DATA_DIR:-$HOME/sfdrs-data}"
BRANCH="${SFDRS_BRANCH:-main}"
PY="$CODE/.venv/bin/python"
TODAY="$(date -u +%F)"
LOG="$DATA/logs/forecast_$TODAY.log"
STATE="$DATA/state"
mkdir -p "$DATA/logs" "$STATE"
if [[ -t 1 ]]; then exec > >(tee -a "$LOG") 2>&1     # started by hand: show it on screen AND keep the log
else exec >>"$LOG" 2>&1; fi                          # started by the timer: log only
echo "log: $LOG"
echo; echo "===== $(date -u '+%F %T') UTC  run_daily.sh $*"

if [[ "${1:-}" != "--force" && -f "$STATE/done_$TODAY" ]]; then
  echo "today's forecast is already done ($(cat "$STATE/done_$TODAY")) - nothing to do"; exit 0
fi

# ---- 2. code update
OLD="$(git -C "$CODE" rev-parse HEAD 2>/dev/null || echo none)"
if git -C "$CODE" fetch --quiet origin "$BRANCH"; then
  git -C "$CODE" reset --quiet --hard "origin/$BRANCH"
else
  echo "⚠ git fetch failed (no network or no access) - running the code already here"
fi
NEW="$(git -C "$CODE" rev-parse HEAD)"
[[ "$OLD" != "$NEW" ]] && echo "code updated: ${OLD:0:8} -> ${NEW:0:8}  ($(git -C "$CODE" log -1 --format=%s))"
want="$(sha256sum "$CODE/requirements.txt" | cut -d' ' -f1)"
if [[ "$want" != "$(cat "$CODE/.venv/requirements.sha256" 2>/dev/null)" ]]; then
  echo "requirements.txt changed - updating Python packages"
  "$CODE/.venv/bin/pip" install --quiet --only-binary=:all: -r "$CODE/requirements.txt" \
    || "$CODE/.venv/bin/pip" install --quiet -r "$CODE/requirements.txt"
  echo "$want" > "$CODE/.venv/requirements.sha256"
fi

# ---- 3. forecast
ARGS=()
if [[ "$(date -u +%H)" -lt 14 ]]; then ARGS+=(--wait-for-today); fi
TO=(timeout 4h)
[[ -t 0 ]] && TO=(timeout --foreground 4h)          # started by hand: let Ctrl+C reach the forecast
CAP=()                                               # started by hand: the same memory cap as the timer gets, if possible
if [[ -t 0 ]] && command -v systemd-run >/dev/null && systemd-run --user --scope --quiet true 2>/dev/null; then
  CAP=(systemd-run --user --scope --quiet -p MemoryHigh=75% -p MemoryMax=85% -p MemorySwapMax=512M)
fi
run() { (cd "$CODE" && nice -n 10 "${CAP[@]}" "${TO[@]}" "$PY" -u run_forecast.py "${ARGS[@]}"); }
run; rc=$?

# ---- 4. roll back a bad update
if [[ $rc -eq 137 ]]; then
  echo "✗ the forecast used too much memory and was stopped (the Pi stayed up). Not retrying."
  (cd "$CODE" && "$PY" -c "import notify; notify.send('Forecast stopped: out of memory', 'The run hit the memory cap. Check LOW_MEMORY / UKV_BANDS, or use a Pi with more memory.')") || true
elif [[ $rc -ne 0 && $rc -ne 75 && -f "$STATE/last_good_commit" ]]; then
  GOOD="$(cat "$STATE/last_good_commit")"
  if [[ "$GOOD" != "$NEW" ]]; then
    echo "⚠ forecast failed (exit $rc) with ${NEW:0:8}; rolling back to the last good commit ${GOOD:0:8} and trying again"
    git -C "$CODE" reset --quiet --hard "$GOOD"
    run; rc=$?
    if [[ $rc -eq 0 ]]; then
      (cd "$CODE" && "$PY" -c "import notify; notify.send('Forecast made with the PREVIOUS code', 'The latest commit ${NEW:0:8} failed and was rolled back to ${GOOD:0:8}. Fix it and push again; the Pi will retry the new code tomorrow.')") || true
    fi
  fi
fi

case $rc in
  0)  git -C "$CODE" rev-parse HEAD > "$STATE/last_good_commit"
      echo "$(date -u '+%T') UTC, code $(git -C "$CODE" rev-parse --short HEAD)" > "$STATE/done_$TODAY"
      find "$STATE" -name 'done_*' -mtime +30 -delete; find "$DATA/logs" -name '*.log' -mtime +60 -delete
      echo "✓ done" ;;
  75) echo "today's ECMWF run is not published yet - the 14:15 UTC attempt will try again" ;;
  *)  echo "✗ forecast failed (exit $rc) - a failure message was e-mailed by the forecast itself" ;;
esac
[[ -t 2 ]] || sleep 0.5                              # let the on-screen copy finish writing
exit $(( rc == 75 ? 0 : rc ))
