"""Refresh Fix10 scalar reports in a detached process; no model/runtime imports."""

import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import time


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project/"cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2")
    parser.add_argument("--output", type=Path, default=project/"numerical_experiment/picar/plan19_results.ipynb")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(project/"cache/matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    from numerical_experiment.picar_alignment_coverage import report
    directory = args.root/"reporting"
    directory.mkdir(exist_ok=True)
    with (directory/"live-report.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        producer = Path(__file__).read_bytes()
        copy = directory/("live-report-producer-"+hashlib.sha256(producer).hexdigest()+".py")
        if not copy.exists():
            copy.write_bytes(producer)
        while True:
            report = importlib.reload(report)
            report.build_notebook(args.root, args.output, base_notebook=args.root/"history.ipynb")
            progress = json.loads((args.root/"progress.json").read_text())
            print(json.dumps({"status": progress.get("status"), "stage": progress.get("stage"),
                "refreshed_at_unix": time.time()}), flush=True)
            if args.once or progress.get("status") != "running":
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
