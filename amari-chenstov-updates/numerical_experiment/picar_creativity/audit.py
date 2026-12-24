"""Complete-path and held-out pairing audit."""

from .config import CHECKPOINTS, CONDITIONS, TOTAL


def audit(runs, baseline):
    if set(runs) != set(CONDITIONS) or not baseline["learner_unchanged"]:
        raise ValueError("missing path or unmatched baseline")
    for condition, r in runs.items():
        if r["condition"] != condition or r["n"] != TOTAL:
            raise ValueError("incomplete or mislabeled practice history")
        cursor, ids, admitted = 0, set(), 0
        for ep in r["episodes"]:
            if ep["evaluation"] or ep["n"] != cursor or ep["episode_id"] in ids:
                raise ValueError("overlapping or nonconsecutive practice rows")
            cursor += ep["interval_count"]
            admitted += ep["accepted_decisions"]
            ids.add(ep["episode_id"])
        if cursor != TOTAL or r["retired"] > admitted:
            raise ValueError("physical/admission accounting does not close")
        keys = [(p["n"], p["environment"]) for p in r["evaluations"]]
        if sorted(keys) != [(n, level) for n in CHECKPOINTS for level in ("final_A", "initial_A")]:
            raise ValueError("not all unassisted test panels are complete")
        for panel in r["evaluations"]:
            ref = next(p for p in baseline["evaluations"] if p["environment"] == panel["environment"])
            reference = [row["seed"] for row in ref["episodes"]]
            actual = [row["seed"] for row in panel["episodes"]]
            if actual != reference[:len(actual)] or any(not row["evaluation"] for row in panel["episodes"]):
                raise ValueError("test outcomes are not paired by layout")
    return {"passed": True, "fresh_paths": len(runs), "fresh_intervals": TOTAL * len(runs),
            "independent_learning_blocks": 1}
