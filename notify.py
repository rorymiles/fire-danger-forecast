"""
Alerts for long unattended runs (used by run_hindcast.py and run_forecast.py; copy of hindcast/notify.py).

Sends a message by iMessage and/or email when the run
  * finishes (each phase), or fails (with the error), or is killed (terminal closed, SIGTERM),
  * has printed nothing for `stall_minutes` (possible stall; also fires when the Mac wakes from sleep),
  * is still running, every `progress_every_hours` (a "still alive" line with what it is doing).
Everything is also appended to notify_log.txt next to this file, whatever channels are on.

Setup: edit notify_config.json (same folder), then test with:   python notify.py --test
A message can only be sent while the process is alive. If the Mac loses power or goes offline for good, no
message is possible; the stall warning arrives when it wakes. Keep it plugged in and use `caffeinate -is`.

Nothing here can stop a run: every send is wrapped so that a failed alert is printed and ignored.
"""
from __future__ import annotations

import json
import os
import platform
import signal
import smtplib
import ssl
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The forecast has its own notify_config.json. Until you make one, the hindcast's file is used if it is there
# (same Mac), so alerts work straight away; on another machine (cron) copy notify_config.example.json to notify_config.json.
CONFIG = HERE / "notify_config.json"
if os.environ.get("SFDRS_NOTIFY_CONFIG"):                     # the Raspberry Pi keeps it outside the git checkout
    CONFIG = Path(os.environ["SFDRS_NOTIFY_CONFIG"]).expanduser()
elif not CONFIG.exists() and (HERE.parent / "hindcast" / "notify_config.json").exists():
    CONFIG = HERE.parent / "hindcast" / "notify_config.json"
LOG = Path(os.environ["SFDRS_DATA_DIR"]).expanduser() / "notify_log.txt" if os.environ.get("SFDRS_DATA_DIR") else HERE / "notify_log.txt"

_cfg = None
_label = "forecast"
_status = "starting"
_t0 = time.time()
_last = time.time()          # last time anything was printed
_stalled = False
_final_sent = False
_stop = threading.Event()
_lock = threading.Lock()


def _config() -> dict:
    global _cfg
    if _cfg is None:
        try:
            _cfg = json.loads(CONFIG.read_text())
        except Exception:    # noqa: BLE001 - missing or invalid file: alerts off, run unaffected
            _cfg = {}
    return _cfg


def _hms(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


def _imessage(to: str, text: str):
    script = ('on run argv\n tell application "Messages"\n set s to 1st service whose service type = iMessage\n'
              ' set b to buddy (item 1 of argv) of s\n send (item 2 of argv) to b\n end tell\nend run')
    r = subprocess.run(["osascript", "-e", script, to, text], capture_output=True, text=True, timeout=90)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300] or "osascript failed")


def _email(c: dict, subject: str, body: str, attachments=(), html=None):
    pw = os.environ.get(c.get("password_env") or "") or None
    if not pw and c.get("keychain_service") and sys.platform == "darwin":       # macOS Keychain: security add-generic-password -s sfdrs-smtp -a <user> -w
        r = subprocess.run(["security", "find-generic-password", "-s", c["keychain_service"], "-w"],
                           capture_output=True, text=True, timeout=30)
        pw = r.stdout.strip() or None
    if not pw:
        raise RuntimeError("no SMTP password (set the env var named in password_env, or add it to the Keychain)")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, c.get("from") or c["username"], c["to"]
    msg.set_content(body)
    if html:
        msg.add_alternative(html, subtype="html")
    import mimetypes
    for fname, data in attachments:
        ctype = mimetypes.guess_type(fname)[0] or "application/octet-stream"
        maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=fname)
    ctx = ssl.create_default_context()
    if c.get("ssl"):
        with smtplib.SMTP_SSL(c["host"], int(c.get("port", 465)), context=ctx, timeout=60) as s:
            s.login(c["username"], pw)
            s.send_message(msg)
    else:
        with smtplib.SMTP(c["host"], int(c.get("port", 587)), timeout=60) as s:
            s.starttls(context=ctx)
            s.login(c["username"], pw)
            s.send_message(msg)


def send(title: str, body: str = "") -> dict:
    """Send to every enabled channel. Never raises. Returns {channel: 'ok' or error text}."""
    cfg = _config()
    label = cfg.get("label", _label)
    subject = f"[{label}] {title}"
    text = f"{subject}\n{body}".strip()
    text += f"\n(elapsed {_hms(time.time() - _t0)}, {platform.node()})"
    results = {}
    with _lock:
        try:
            with open(LOG, "a") as f:
                f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {subject}  {body}\n")
        except Exception:    # noqa: BLE001
            pass
        im = cfg.get("imessage") or {}
        if im.get("enabled") and im.get("to") and sys.platform == "darwin":     # iMessage needs the Mac's Messages app
            try:
                _imessage(im["to"], text[:1200])
                results["imessage"] = "ok"
            except Exception as ex:     # noqa: BLE001
                results["imessage"] = f"{type(ex).__name__}: {ex}"
        em = cfg.get("email") or {}
        if em.get("enabled") and em.get("to"):
            try:
                _email(em, subject, text)
                results["email"] = "ok"
            except Exception as ex:     # noqa: BLE001
                results["email"] = f"{type(ex).__name__}: {ex}"
    for ch, r in results.items():
        if r != "ok":
            print(f"  ⚠ Alert by {ch} failed: {r}", file=sys.__stderr__)
    return results


def status(text: str):
    """What the run is doing now (shown in 'still running' and stall messages)."""
    global _status
    _status = text


def failed(exc: BaseException):
    global _final_sent
    if _final_sent:
        return
    _final_sent = True
    tb = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    last = "\n".join(traceback.format_exc().strip().splitlines()[-12:])
    send("FAILED", f"{tb}\nWhile: {_status}\n{last}")


def finish(title: str, body: str = ""):
    global _final_sent
    _final_sent = True
    send(title, body)


def _report(run: dict):
    """(subject, plain text, html, attachments) for the e-mail sent when a forecast finishes."""
    import io
    import zipfile
    import numpy as np
    import pandas as pd
    import xarray as xr
    import config as C
    d, out = run["date"], Path(run["out"])
    rows, lines = [], []
    sources = []
    ukv = out / f"fire_danger_grids_{d:%Y%m%d}.nc"
    ecm = out / "data" / f"ecmwf_grids_{d:%Y%m%d}.nc"
    if ecm.exists():
        sources.append(("ECMWF", ecm))
    if run.get("ukv") and ukv.exists():
        sources.append(("UKV 2 km", ukv))
    elif ukv.exists() and not sources:
        sources.append(("ECMWF", ukv))
    for name, p in sources:
        try:
            with xr.open_dataset(p) as g:
                m = g["scotland_mask"].values.astype(bool) if "scotland_mask" in g else None
                dates = [t for t in pd.DatetimeIndex(g.date.values) if t >= pd.Timestamp(d)][:C.SHOW_DAYS]
                for t in dates:
                    def pct(v, fn):
                        if v not in g:
                            return None
                        a = g[v].sel(date=t).values
                        a = a[m] if m is not None and m.shape == a.shape else a.ravel()
                        a = a[np.isfinite(a)]
                        return round(100 * float(np.mean(fn(a))), 0) if a.size else None
                    rows.append({"source": name, "date": f"{t:%a %-d %b}",
                                 f"FFMC≥{C.FFMC_THRESHOLDS[0]:g}": pct("FFMC", lambda a: a >= C.FFMC_THRESHOLDS[0]),
                                 f"FFMC≥{C.FFMC_THRESHOLDS[1]:g}": pct("FFMC", lambda a: a >= C.FFMC_THRESHOLDS[1]),
                                 f"ISI≥{C.ISI_THRESHOLDS[0]:g}": pct("ISI", lambda a: a >= C.ISI_THRESHOLDS[0]),
                                 f"GSI≤{C.GSI_FLAGS[0]:g}": pct("GSI", lambda a: a <= C.GSI_FLAGS[0]),
                                 "iGSI=0": pct("iGSI", lambda a: a < C.IGSI_FLAGS[1])})
        except Exception as ex:  # noqa: BLE001
            lines.append(f"({name} summary not available: {type(ex).__name__}: {ex})")
    tab = pd.DataFrame(rows)
    subject = f"Scotland fire danger forecast {d:%-d %b %Y} (v{C.VERSION})"
    intro = (f"Forecast issued {d:%A %-d %B %Y}, 00 UTC, for 5 days. Sources: ECMWF IFS"
             + (", Met Office UKV 2 km" if run.get("ukv") else " (UKV was not available today)") + " and EFFIS.\n"
             "Numbers below are the share of Scotland's land cells (%) at or beyond each calibrated threshold.\n"
             "GSI/iGSI flags are calibrated on summer fires; they have no skill in spring. Prototype, not for operational use.")
    text = intro + "\n\n" + (tab.to_string(index=False) if len(tab) else "(no summary)") + "\n" + "\n".join(lines)
    html = ("<p>" + intro.replace("\n", "<br>") + "</p>" + (tab.to_html(index=False, na_rep="–", border=0) if len(tab) else "")
            + "<p>The interactive page is attached (zipped: open the zip, then open the .html file in a browser).</p>")
    att, budget = [], C.REPORT_MAX_MB * 1e6
    page = out / f"interactive_{d:%Y%m%d}.html"
    if C.REPORT_ATTACH_HTML and page.exists():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(page, page.name)
        if buf.tell() < budget:
            att.append((page.stem + ".zip", buf.getvalue()))
            budget -= buf.tell()
    for p in sorted(out.glob(f"day*_*.png"))[:max(0, int(C.REPORT_ATTACH_DAYS))]:
        b = p.read_bytes()
        if len(b) < budget:
            att.append((p.name, b))
            budget -= len(b)
    return subject, text, html, att


def finish_report(run: dict):
    """End of a successful forecast: the e-mail report (page attached) plus a short iMessage. Never raises."""
    global _final_sent
    _final_sent = True
    cfg = _config()
    try:
        subject, text, html, att = _report(run)
    except Exception as ex:  # noqa: BLE001
        send("Forecast finished", f"(report could not be built: {type(ex).__name__}: {ex})")
        return
    em = cfg.get("email") or {}
    if em.get("enabled") and em.get("to"):
        try:
            _email(em, subject, text, attachments=att, html=html)
            print(f"  ✓ report e-mailed to {em['to']} ({sum(len(b) for _, b in att) / 1e6:.1f} MB attached)")
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠ report e-mail failed: {type(ex).__name__}: {ex}", file=sys.__stderr__)
    im = cfg.get("imessage") or {}
    if im.get("enabled") and im.get("to") and sys.platform == "darwin":
        try:
            _imessage(im["to"], subject + "\n" + text[:900])
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠ iMessage failed: {ex}", file=sys.__stderr__)
    try:
        with open(LOG, "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  [report] {subject}\n")
    except Exception:  # noqa: BLE001
        pass


class _Tee:
    """Passes output through and records that the run is alive."""
    def __init__(self, stream):
        self._s = stream

    def write(self, x):
        global _last
        _last = time.time()
        return self._s.write(x)

    def flush(self):
        return self._s.flush()

    def __getattr__(self, name):
        return getattr(self._s, name)


def _watch():
    global _stalled
    cfg = _config()
    stall = float(cfg.get("stall_minutes", 120)) * 60
    every = float(cfg.get("progress_every_hours", 3)) * 3600
    last_prog = time.time()
    while not _stop.wait(30):
        idle = time.time() - _last
        if idle > stall and not _stalled:
            _stalled = True
            send("Possible stall", f"No output for {_hms(idle)}. Last status: {_status}. "
                                   "(If the Mac slept, this arrives when it wakes up.)")
        elif idle <= stall and _stalled:
            _stalled = False
            send("Running again", f"Output has resumed. Status: {_status}")
        if every and time.time() - last_prog > every:
            last_prog = time.time()
            send("Still running", _status)


def _on_signal(signum, _frame):
    global _final_sent
    name = signal.Signals(signum).name
    if not _final_sent:
        _final_sent = True
        send("STOPPED", f"The process received {name} (terminal closed or killed). Last status: {_status}")
    _stop.set()
    sys.exit(128 + signum)


def start(label: str):
    """Call once at the start of a run: tee the output, start the watcher, catch kill signals."""
    global _label, _t0, _last
    _label, _t0, _last = label, time.time(), time.time()
    sys.stdout, sys.stderr = _Tee(sys.stdout), _Tee(sys.stderr)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except Exception:    # noqa: BLE001
            pass
    cfg = _config()
    on = [k for k in ("imessage", "email") if (cfg.get(k) or {}).get("enabled")]
    print("Alerts: " + (", ".join(on) if on else "none configured (edit notify_config.json); log only") +
          f"  ·  stall warning after {cfg.get('stall_minutes', 120)} min without output")
    if on and cfg.get("notify_start", True):     # set "notify_start": false to get only the finish / failure messages
        send("Started", label)
    threading.Thread(target=_watch, daemon=True).start()


if __name__ == "__main__":
    if "--test-report" in sys.argv:      # python notify.py --test-report 2026-11-28  (e-mails the report of a finished run)
        import config as C
        from datetime import date as _date
        _d = _date.fromisoformat(sys.argv[sys.argv.index("--test-report") + 1])
        finish_report({"date": _d, "out": C.OUTPUT_DIR / f"{_d:%Y-%m-%d}", "ukv": True})
        sys.exit(0)
    if "--test" in sys.argv:
        r = send("Test message", "If you can read this, alerts work.")
        print("Channels tried:", r or "none enabled (edit notify_config.json)")
        print(f"Log: {LOG}")
