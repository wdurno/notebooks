"""Fixed-layout return summaries used before fresh-condition selection."""

import math

from .config import STM_COUNTS, TOTAL


def panel_values(panel, common=False):
    episodes = panel["episodes"]
    if common:
        by_index = {e.get("panel_index", i): e for i, e in enumerate(episodes)}
        if not set(range(4)) <= by_index.keys():
            raise ValueError("common-four panel incomplete")
        episodes = [by_index[i] for i in range(4)]
    if not episodes:
        raise ValueError("empty evaluation panel")
    return [float(e["task_return"]) for e in episodes]


def budget_average(summary, environment):
    points = sorted((float(p.get("acquired_count", p["n"])),
                     sum(panel_values(p, True))/4)
                    for p in summary["evaluations"] if p["environment"] == environment)
    if not points or points[0][0] != 0 or points[-1][0] < TOTAL:
        raise ValueError("budget average needs initial and complete endpoint")
    area = 0.
    for (a, ya), (b, yb) in zip(points, points[1:]):
        if b <= a:
            raise ValueError("acquisition checkpoints are not increasing")
        hi = min(b, TOTAL)
        if a >= TOTAL:
            break
        yh = ya+(yb-ya)*(hi-a)/(b-a)
        area += .5*(ya+yh)*(hi-a)
    return area/TOTAL


def endpoint(summary, environment):
    panels = [p for p in summary["evaluations"]
              if p["environment"] == environment and p["n"] == TOTAL]
    if len(panels) != 1 or len(panels[0]["episodes"]) != 8:
        raise ValueError("eight-layout endpoint required")
    values = panel_values(panels[0])
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite task return")
    return sum(values)/8


def choose(results):
    controls = [s for s in results if s["settings"]["condition"] == "R"]
    if len(controls) != 1:
        raise ValueError("exactly one development control required")
    reference = endpoint(controls[0], "initial_A")
    candidates = []
    for s in results:
        settings = s["settings"]
        if settings["condition"] == "R":
            continue
        gap = endpoint(s, "initial_A")-reference
        candidates.append({"shape": settings["shape"], "unit_path": s["unit_path"],
            "recipe": settings["recipe"], "retention_gap": gap,
            "matched": abs(gap) <= 1.,
            "budget_return": budget_average(s, "final_A"),
            "stm_parameters": STM_COUNTS[settings["shape"]],
            "active_seconds": s["active_seconds"]})
    if not candidates:
        raise ValueError("no valid FD candidate")
    matched = [r for r in candidates if r["matched"]]
    pool = matched
    if not pool:
        minimum = min(abs(r["retention_gap"]) for r in candidates)
        pool = [r for r in candidates if abs(r["retention_gap"]) <= minimum+1e-12]
    best = max(r["budget_return"] for r in pool)
    near = [r for r in pool if r["budget_return"] >= best-.25]
    selected = min(near, key=lambda r: (r["stm_parameters"], r["active_seconds"], r["shape"]))
    return {"selected_shape": selected["shape"], "selected_recipe": selected["recipe"],
            "selected_unit": selected["unit_path"], "retention_matched": bool(matched),
            "reference_return": reference, "candidates": candidates,
            "reason": ("Retention-matched candidate with highest Final-A budget-averaged return; "
                       "within .25 prefer fewer STM parameters, then lower cost."
                       if matched else
                       "No retention match: smallest absolute gap, then Final-A return and size/cost rule.")}


def correction_required(state, selection, hours):
    """Replay an already-admitted correction regardless of the later ledger."""
    return bool(state.get("correction_run")) or (
        not selection["retention_matched"] and hours < 11.5)
