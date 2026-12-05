"""User-authorized completion of Fix 8's single pending assessment and audit."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from numerical_experiment.picar_timely_coaching import VERSION
from numerical_experiment.picar_timely_coaching.config import fingerprints
from numerical_experiment.picar_timely_finish import _publish


OPERATIONAL_VERSION = "plan19-phase3-fix8-final-case-v1"
HARD_STOP_HOURS = 7.9
RESERVE_HOURS = 8. - HARD_STOP_HOURS


def finish(root, *, offline=False, clear_stop=False, support_seconds=0.):
    began = time.monotonic()
    from numerical_experiment.picar_timely_coaching import campaign

    root = Path(root).resolve()
    completed = campaign.read_completed(root)
    if completed is not None:
        return completed
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support seconds must be finite and nonnegative")
    progress = json.loads((root / "progress.json").read_text())
    config = json.loads((root / "orchestration/config.json").read_text())
    protocol = config.get("protocol", {})
    if (config.get("version") != VERSION or protocol.get("max_hours") != 8.
            or protocol.get("conditions") != ["G"] or protocol.get("total") != 1024
            or protocol.get("learning_hours") != 4.75 or progress.get("planned_units") != 16):
        raise ValueError("final-case completion requires the unchanged authorized Fix 8 scope")
    directory = root / "reporting/final_case_finish"
    activated = (directory / "protocol.json").is_file()
    active = progress.get("active_progress", {})
    panels = active.get("evaluation_preview", [])
    endpoints = {p["environment"]: p["episodes"] for p in panels if p.get("n") == 1024}
    initial = (progress.get("status") == "budget_paused" and progress.get("stage") == "trajectory 1"
               and active.get("stage") == "evaluate" and active.get("n", 0) >= 1024
               and endpoints == {"initial_A": 8, "moderate_A": 7})
    continued = activated and progress.get("status") in ("running", "paused", "error", "budget_paused")
    if progress.get("completed_units", 0) < 14 or not (initial or continued):
        raise ValueError("only the saved final test episode and campaign audit may be resumed")
    if (progress.get("status") == "paused" or (root / "STOP").exists()) and not clear_stop:
        raise ValueError("explicit --clear-stop is required after a user pause")
    if progress["charged_seconds"] >= HARD_STOP_HOURS * 3600:
        raise ValueError("final-case closeout reserve has been reached")
    if fingerprints() != config["sources"]:
        raise ValueError("frozen scientific sources changed")
    payload = Path(__file__).read_bytes()
    note = {"version": OPERATIONAL_VERSION, "scientific_version": VERSION,
            "absolute_ceiling_hours": 8., "scientific_hard_stop_hours": HARD_STOP_HOURS,
            "closeout_reserve_hours": RESERVE_HOURS,
            "reason": "User authorized a few more minutes on 2026-11-30 to finish the last test and audit.",
            "scope": "one pending moderate-A assessment episode and final audit; no new learning",
            "scientific_sources_sha256": hashlib.sha256(json.dumps(config["sources"], sort_keys=True).encode()).hexdigest(),
            "wrapper_sha256": hashlib.sha256(payload).hexdigest()}
    _publish(directory / "producer.py", payload)
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2) + "\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    previous = campaign.CLOSEOUT_HOURS
    try:
        campaign.CLOSEOUT_HOURS = RESERVE_HOURS
        return campaign.run(root, resume=True, offline=offline, max_hours=8.,
                            support_seconds=max(support_seconds, progress.get("support_seconds", 0.))
                            + time.monotonic() - began)
    finally:
        campaign.CLOSEOUT_HOURS = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.)
    args = parser.parse_args()
    print(json.dumps(finish(args.root, offline=args.offline, clear_stop=args.clear_stop,
                            support_seconds=args.support_seconds), sort_keys=True))


if __name__ == "__main__":
    main()
