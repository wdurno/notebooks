"""Publish bounded artifact-only Fix11 views while the detached worker runs."""

import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path,
        default=project/"cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2")
    parser.add_argument("--output", type=Path, default=project/"numerical_experiment/picar/plan19_results.ipynb")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(project/"cache/matplotlib"))
    directory = args.root/"reporting"
    directory.mkdir(parents=True, exist_ok=True)
    from . import report
    with (directory/"live-report.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            progress_file = args.root/"progress.json"
            if progress_file.exists():
                try:
                    report = importlib.reload(report)
                    report.build_notebook(args.root, args.output, base_notebook=args.root/"history.ipynb")
                    state = json.loads(progress_file.read_text())
                    print(json.dumps({"status": state.get("status"), "stage": state.get("stage"),
                                      "refreshed_at_unix": time.time()}), flush=True)
                    if args.once or state.get("status") != "running":
                        break
                except Exception as exc:
                    print(json.dumps({"report_error": f"{type(exc).__name__}: {exc}"}), flush=True)
                    if args.once:
                        raise
            elif args.once:
                raise FileNotFoundError(progress_file)
            time.sleep(30)


if __name__ == "__main__":
    main()
