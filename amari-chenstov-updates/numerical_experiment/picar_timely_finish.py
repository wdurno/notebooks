"""Recovery-only use of unused Fix 8 closeout time; never extend eight hours."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from numerical_experiment.picar_timely_coaching.config import fingerprints
from numerical_experiment.picar_timely_coaching import VERSION


OPERATIONAL_VERSION = "plan19-phase3-fix8-closing-reserve-v1"
RESERVE_HOURS = .25


def _publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("closing-reserve provenance differs")
        return
    fd, name = tempfile.mkstemp(prefix=".closing-reserve-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def finish(root, *, offline=False, clear_stop=False):
    began = time.monotonic()
    from numerical_experiment.picar_timely_coaching import campaign

    root = Path(root).resolve()
    completed = campaign.read_completed(root)
    if completed is not None:
        return completed
    progress = json.loads((root / "progress.json").read_text())
    config = json.loads((root / "orchestration/config.json").read_text())
    protocol = config.get("protocol", {})
    if (config.get("version") != VERSION or protocol.get("max_hours") != 8.
            or protocol.get("conditions") != ["G"] or protocol.get("total") != 1024
            or protocol.get("learning_hours") != 4.75):
        raise ValueError("finish wrapper requires the unchanged authorized Fix 8 scope")
    activated = (root / "reporting/closing_reserve/protocol.json").is_file()
    final_stage = (progress.get("stage", "").strip() in ("trajectory 1", "final_audit")
                   or (progress.get("completed_trajectories") == 1 and progress.get("completed_units", 0) >= 14))
    initial_stop = progress.get("status") == "budget_paused" and final_stage
    continued = (activated and progress.get("status") in ("running", "paused", "error", "budget_paused")
                 and progress.get("completed_units", 0) >= 14)
    if progress.get("planned_units") != 16 or not (initial_stop or continued):
        raise ValueError("finish wrapper only resumes the final stream/audit after its budget stop")
    if progress.get("status") == "paused" and not clear_stop:
        raise ValueError("explicit --clear-stop is required after a user pause")
    if progress["charged_seconds"] >= (8. - RESERVE_HOURS) * 3600:
        raise ValueError("fifteen-minute closeout reserve has been reached")
    if fingerprints() != config["sources"]:
        raise ValueError("frozen scientific sources changed")
    payload = Path(__file__).read_bytes()
    note = {"version": OPERATIONAL_VERSION, "scientific_version": VERSION,
            "absolute_ceiling_hours": 8., "previous_closeout_reserve_hours": .5,
            "closeout_reserve_hours": RESERVE_HOURS, "scientific_hard_stop_hours": 7.75,
            "reason": "Reporting/tests were prepared during GPU execution; finish only the already authorized scope.",
            "scientific_sources_sha256": hashlib.sha256(json.dumps(config["sources"], sort_keys=True).encode()).hexdigest(),
            "wrapper_sha256": hashlib.sha256(payload).hexdigest()}
    _publish(root / "reporting/closing_reserve/producer.py", payload)
    _publish(root / "reporting/closing_reserve/protocol.json",
             (json.dumps(note, sort_keys=True, indent=2) + "\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    previous = campaign.CLOSEOUT_HOURS
    try:
        # Only this operational stop guard changes. All original numerical
        # sources, resolved identities, RNGs and trajectory state stay intact.
        campaign.CLOSEOUT_HOURS = RESERVE_HOURS
        return campaign.run(root, resume=True, offline=offline, max_hours=8.,
                            support_seconds=progress.get("support_seconds", 0.) + time.monotonic() - began)
    finally:
        campaign.CLOSEOUT_HOURS = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    args = parser.parse_args()
    print(json.dumps(finish(args.root, offline=args.offline, clear_stop=args.clear_stop), sort_keys=True))


if __name__ == "__main__":
    main()
