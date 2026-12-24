"""Artifact-only current-context report heartbeat (15 minutes by default)."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time


def main(argv=None):
    from . import report
    try:
        from .config import OUTPUT, NOTEBOOK
    except ModuleNotFoundError as exc:
        if exc.name != __package__ + ".config":
            raise
        OUTPUT, NOTEBOOK = report.DEFAULT_ROOT, report.NOTEBOOK

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--interval", type=float, default=900.)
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
                report.build_notebook(args.root, args.notebook, base_notebook=args.root / "history.ipynb")
                path = args.root / "progress.json"
                state = report._json(report._read(path, report.MAX_PROGRESS_BYTES), path) if path.exists() else {}
                print(json.dumps({"status": state.get("status", "missing / incomplete"),
                                  "stage": state.get("stage"), "refreshed_at_unix": time.time()}), flush=True)
                if args.once or state.get("status") in {"completed", "stopped", "failed", "budget_exhausted",
                        "paused", "allocation_limited", "engineering_review_required", "readiness_complete",
                        "software_complete", "initialization_complete", "development_complete"}:
                    return
            except Exception as exc:
                print(json.dumps({"report_error": f"{type(exc).__name__}: {exc}"}), flush=True)
                if args.once:
                    raise
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
