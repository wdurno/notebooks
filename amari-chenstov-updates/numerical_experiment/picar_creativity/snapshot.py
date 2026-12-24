"""Publish compact report evidence from committed simulator summaries."""

from pathlib import Path

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.runtime import utc_now
from numerical_experiment.picar.storage import _atomic_bytes

from .config import CHECKPOINTS, TOTAL, seed

PANEL_NAMES = {"initial_A": "Initial A", "final_A": "Final A"}


def panel_ids(count):
    return {label: [str(seed(f"assessment:panel:{key}:{i}")) for i in range(count)]
            for key, label in PANEL_NAMES.items()}


def evaluation(rows, condition, count):
    events = {}
    for panel in rows:
        n = panel["n"]
        row = events.setdefault(n, {"n": n, "condition": condition, "panels": []})
        if "fitted_through" in panel:
            row["fitted_prefix"] = panel["fitted_through"]
        layouts = []
        for ep in panel["episodes"]:
            layout = {"layout_id": str(ep["seed"]), "blocked": bool(ep["blocked"]),
                      "clean_success": bool(ep["clean_success"]),
                      "clean_passage": bool(ep["clean_passage"]) if ep["blocked"] else None,
                      "discounted_return": ep["task_return"],
                      "failure_mode": ep.get("end_reason") or "unknown"}
            if ep.get("clean_closest_approach_m") is not None:
                layout["closest_approach"] = ep["clean_closest_approach_m"]
            layouts.append(layout)
        row["panels"].append({"difficulty": PANEL_NAMES[panel["environment"]], "layouts": layouts,
            "complete": len(layouts) == (8 if n in (0, TOTAL) else count)})
    return list(events.values())


def practice(rows, run):
    episodes = run.get("episodes", [])
    coach = run.get("coaching_metrics", [])
    for row in rows:
        n = row["n"]
        subset = [ep for ep in episodes if ep["n"] + ep["interval_count"] <= n]
        ids = {ep["episode_id"] for ep in subset}
        advice = [ep for ep in coach if ep["episode_id"] in ids]
        if subset:
            row["accepted_decisions"] = sum(ep["accepted_decisions"] for ep in subset)
            row["simulated_seconds"] = sum(ep["simulated_seconds"] for ep in subset)
            row["practice"] = {
                "clean_wins": sum(ep["clean_success"] for ep in subset),
                "recovered_wins": sum(ep["recovered_success"] for ep in subset),
                "resets": len(subset), "contact_onsets": sum(ep["unsafe_contact_onsets"] for ep in subset),
                "contact_seconds": sum(ep["unsafe_contact_s"] for ep in subset),
                "recoveries": sum(ep["useful_recovery"] for ep in subset),
                "gate_opportunities": sum(ep["windows"] for ep in advice),
                "gate_openings": sum(ep["enabled"] for ep in advice),
                "hint_deliveries": sum(ep["cues"] for ep in advice),
                "coaching_seconds": sum(ep["active_instruction_seconds"] for ep in advice),
                "fallbacks": sum(ep["delivery_health"]["fallback_rows"] for ep in subset),
                **{output: sum(ep[raw] for ep in subset if ep.get(raw) is not None) for output, raw in (
                    ("visual_reward", "visual_reward_raw"), ("contact_reward", "unsafe_contact_reward_raw"),
                    ("success_reward", "success_reward_raw"), ("timeout_reward", "timeout_reward_raw"))},
            }


def recordings(root, run, condition, *, baseline=False):
    media, counts = [], {}
    episodes = [] if baseline else run.get("episodes", [])
    panels = [ep for p in run.get("evaluations", []) if baseline or p["n"] != 0 for ep in p["episodes"]]
    for ep in [*episodes, *panels]:
        videos = ep.get("videos") or []
        video = videos[0].get("path") if isinstance(videos, list) and videos else None
        if not isinstance(video, str):
            continue
        path = (Path(ep["episode_artifact"]).parent.parent / video).resolve()
        if not path.is_file() or not path.is_relative_to(root):
            continue
        difficulty = ("Initial A" if ep["difficulty"] <= .1 else
                      "Final A" if ep["difficulty"] >= .9 else "Transition A")
        kind = "test" if ep["evaluation"] else "practice"
        outcome = "Clean success" if ep["clean_success"] else "Recovered success" if ep["recovered_success"] else "Failure"
        key = kind, difficulty, outcome
        counts[key] = counts.get(key, 0) + 1
        if counts[key] <= 3:
            media.append({"kind": kind, "condition": condition, "difficulty": difficulty,
                          "outcome": outcome, "path": str(path.relative_to(root)),
                          "label": f'{ep["end_reason"]} at {ep["n"]:,} intervals'})
    return media


def publish(root, progress, *, runs, baseline, count, timing, diagnostics, branches, warnings, build):
    rows, media = [], []
    if baseline:
        rows += evaluation(baseline["evaluations"], "shared", count)
        media += recordings(root, baseline, "shared", baseline=True)
    for condition, run in runs.items():
        checkpoints = evaluation([p for p in run["evaluations"] if p["n"]], condition, count)
        practice(checkpoints, run)
        rows.extend(checkpoints)
        media.extend(recordings(root, run, condition))
    payload = {"schema_version": 1, "refreshed_at": utc_now(), "run_id": root.name,
               "progress": progress, "shared_baseline_verified": bool(baseline),
               "design": {"mode": "plan22", "checkpoints": CHECKPOINTS,
                          "common_panel_size": count, "endpoint_panel_size": 8},
               "common_layout_ids": panel_ids(count), "checkpoints": rows,
               "timing": timing[:12], "diagnostics": diagnostics[:24], "branches": branches[:180],
               "recordings": media[:160], "warnings": [s[:390] for s in warnings[-12:]]}
    _atomic_bytes(root / "report_snapshot.json", (canonical_json(payload) + "\n").encode())
    if build:
        from .config import NOTEBOOK
        from .report import build_notebook
        build_notebook(root, NOTEBOOK)
