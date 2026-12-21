"""Install or remove the hourly updater for the current macOS user."""
import os
import plistlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "local.baku-air-quality.refresh"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
DOMAIN = f"gui/{os.getuid()}"


def configure(remove=False):
    if PLIST.exists():
        subprocess.run(["launchctl", "bootout", f"{DOMAIN}/{LABEL}"], check=False)
    if remove:
        PLIST.unlink(missing_ok=True)
        return
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    log = str(ROOT / "data" / "processed" / "refresh.log")
    config = {
        "Label": LABEL,
        "WorkingDirectory": str(ROOT),
        "ProgramArguments": [sys.executable, "-u", "-m", "src.refresh"],
        "RunAtLoad": True,
        "StartCalendarInterval": {"Minute": 10},
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }
    PLIST.write_bytes(plistlib.dumps(config))
    subprocess.run(["launchctl", "bootstrap", DOMAIN, str(PLIST)], check=True)
    print("Hourly schedule active at minute 10")


if __name__ == "__main__":
    configure(remove="--remove" in sys.argv)
