"""Lightweight scalar-only Fix12 report watchdog (ten-minute refresh by default)."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time


def main(argv=None):
    from . import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=report.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=report.DEFAULT_NOTEBOOK)
    parser.add_argument("--interval", type=float, default=600.)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.interval <= 86400:
        parser.error("--interval must be between 1 and 86400 seconds")
    os.environ.setdefault("MPLBACKEND", "Agg")
    directory = args.root / "reporting"
    report._require(report._safe(directory), "unsafe reporting directory")
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(directory / "matplotlib"))
    lock = directory / "live-report.lock"
    report._require(report._safe(lock), "unsafe report lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                report.build_notebook(args.root, args.output, base_notebook=args.root / "history.ipynb")
                state = report._json(report._read(args.root / "progress.json", report.MAX_PROGRESS_BYTES), "progress")
                print(json.dumps({"status": state.get("status"), "stage": state.get("stage"),
                                  "refreshed_at_unix": time.time()}), flush=True)
                if args.once or state.get("status") in ("completed", "stopped", "failed", "budget_exhausted",
                        "paused", "allocation_limited", "engineering_review_required", "readiness_complete",
                        "audit_complete", "frozen_complete", "development_complete"):
                    return
            except Exception as exc:
                print(json.dumps({"report_error": f"{type(exc).__name__}: {exc}"}), flush=True)
                if args.once:
                    raise
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
