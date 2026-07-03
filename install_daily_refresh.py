#!/usr/bin/env python3
"""
install_daily_refresh.py — Install / uninstall a macOS launchd job that runs
daily_refresh.py at a configurable time every day.

Usage:
    python install_daily_refresh.py install --hour 18 --minute 30
    python install_daily_refresh.py uninstall
    python install_daily_refresh.py status

Idempotent: re-running install overwrites the existing plist + reload.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

LABEL    = "com.archit.trading.daily_refresh"
PLIST    = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
LOG_OUT  = "/tmp/hf_refresh.out.log"
LOG_ERR  = "/tmp/hf_refresh.err.log"
PROJECT  = Path(__file__).resolve().parent
PY       = sys.executable
SCRIPT   = PROJECT / "daily_refresh.py"


def _build_plist(hour: int, minute: int, args: list[str]) -> str:
    args_xml = "\n".join(
        f"        <string>{a}</string>" for a in [str(PY), str(SCRIPT), *args]
    )
    # The XML declaration MUST start at column 0: strict parsers (plistlib/expat)
    # reject ANY leading whitespace before `<?xml`, even though launchd's lenient
    # CoreFoundation parser tolerates it. Build the document literally — NOT via
    # textwrap.dedent, whose common-prefix logic interacted with the injected
    # args block to (a) indent `<?xml` by 4 spaces and (b) scramble the
    # <array> body — so the result is valid under both parsers.
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{args_xml}
    </array>
    <key>WorkingDirectory</key>
    <string>{PROJECT}</string>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>{hour}</integer>
        <key>Minute</key>
        <integer>{minute}</integer>
    </dict>
    <key>StandardOutPath</key>
    <string>{LOG_OUT}</string>
    <key>StandardErrorPath</key>
    <string>{LOG_ERR}</string>
    <key>RunAtLoad</key>
    <false/>
</dict>
</plist>
"""


def install(hour: int, minute: int, refresh_args: list[str]) -> int:
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_text(_build_plist(hour, minute, refresh_args))
    # Unload first if exists (idempotent), then load
    subprocess.run(["launchctl", "unload", str(PLIST)],
                   stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    r = subprocess.run(["launchctl", "load", str(PLIST)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"❌ launchctl load failed: {r.stderr.strip()}", file=sys.stderr)
        return 1
    print(f"✅ Installed daily refresh at {hour:02d}:{minute:02d} local time")
    print(f"   Plist: {PLIST}")
    print(f"   Stdout log: {LOG_OUT}")
    print(f"   Stderr log: {LOG_ERR}")
    print(f"   Run manually now:  python {SCRIPT} " + " ".join(refresh_args))
    return 0


def uninstall() -> int:
    if not PLIST.exists():
        print("ℹ️  No scheduled refresh found.")
        return 0
    subprocess.run(["launchctl", "unload", str(PLIST)],
                   stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    PLIST.unlink()
    print(f"✅ Uninstalled. Plist removed: {PLIST}")
    return 0


def status() -> int:
    if not PLIST.exists():
        print("ℹ️  Not installed.")
        return 0
    print(f"📄 Plist exists: {PLIST}")
    r = subprocess.run(["launchctl", "list", LABEL],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(f"▶️  Loaded:\n{r.stdout}")
    else:
        print(f"⏸️  Not loaded (run: launchctl load {PLIST})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Install/remove daily refresh job")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("install")
    pi.add_argument("--hour", type=int, default=18,
                    help="Hour of day (0-23, local time). Default 18 (6 PM).")
    pi.add_argument("--minute", type=int, default=30,
                    help="Minute (0-59). Default 30.")
    pi.add_argument("--exchanges", default="US",
                    help="CSV of exchanges for bulk-EOD (default: US)")
    pi.add_argument("--universes", default="",
                    help="CSV of saved universe codes to refresh fully")
    pi.add_argument("--tickers", default="",
                    help="CSV of specific tickers (overrides universes)")
    pi.add_argument("--with-fundamentals", action="store_true",
                    help="Also refresh fundamentals + history snapshot")
    pi.add_argument("--snapshot-all", action="store_true", default=True,
                    help="Snapshot every fundamentals row into history daily "
                         "(builds forward time-series; default True)")

    sub.add_parser("uninstall")
    sub.add_parser("status")

    args = ap.parse_args()

    if args.cmd == "install":
        refresh_args: list[str] = []
        if args.exchanges:
            refresh_args += ["--exchanges", args.exchanges]
        if args.universes:
            refresh_args += ["--universes", args.universes]
        if args.tickers:
            refresh_args += ["--tickers", args.tickers]
        if args.with_fundamentals:
            refresh_args += ["--with-fundamentals"]
        if args.snapshot_all:
            refresh_args += ["--snapshot-all"]
        return install(args.hour, args.minute, refresh_args)
    if args.cmd == "uninstall":
        return uninstall()
    if args.cmd == "status":
        return status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
