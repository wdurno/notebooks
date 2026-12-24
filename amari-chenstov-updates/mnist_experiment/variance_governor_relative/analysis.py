"""Fresh whole-replica contrasts, separate from historical Fix 1 results."""

from collections import defaultdict
import numpy as np

from mnist_experiment.variance_governor.analysis import _comparison, crossing
from .config import POLICIES

CONTRASTS = (("F", "Relative G"), ("Frozen", "Relative G"), ("K8", "Relative G"),
             ("Frozen", "K8"), ("F", "K8"), ("F", "Frozen"),
             *(("R", policy) for policy in POLICIES if policy != "R"))


def analyze(records, *, draws=2000, seed=2026122022, partial=True):
    rows = [r for r in records if r["partition"] == "confirmation"]
    groups = defaultdict(dict)
    for r in rows:
        policy, replica = r["policy"], r["replica"]
        if policy not in POLICIES or policy in groups[replica] or not r["valid"]:
            raise ValueError("duplicate, unknown or invalid fresh path")
        if [m["n"] for m in r["metrics"]] != list(range(r["N"] + 1)):
            raise ValueError("incomplete fresh observation clock")
        if not all(np.isfinite(m[k]) and m[k] >= 0 for m in r["metrics"]
                   for k in ("novel_mse", "base_mse", "learning_seconds")):
            raise ValueError("invalid fresh scalar metrics")
        groups[replica][policy] = r
    for group in groups.values():
        if not partial and set(group) != set(POLICIES):
            raise ValueError("incomplete fresh five-condition block")
        parent = next(iter(group.values()))
        keys = ("plan_hash", "asset_id", "layout_hash", "N")
        for r in group.values():
            if (any(r[k] != parent[k] for k in keys)
                    or [m["observations"] for m in r["metrics"]]
                       != [m["observations"] for m in parent["metrics"]]
                    or any(r["metrics"][0][k] != parent["metrics"][0][k]
                           for k in ("novel_mse", "base_mse"))
                    or [(f["seed"], f["selected_replay_ids"]) for f in r["fits"]]
                       != [(f["seed"], f["selected_replay_ids"]) for f in parent["fits"]]):
                raise ValueError("fresh conditions do not share data, clocks, initialization and RNG")
    rng = np.random.default_rng(seed)
    comparisons = {}
    for parent, policy in CONTRASTS:
        left = [r for r in rows if r["policy"] == parent]
        right = [r for r in rows if r["policy"] == policy]
        comparison = _comparison(left, right, draws, rng)
        comparison.update(parent=parent, treatment=policy)
        comparisons[f"{parent}->{policy}"] = comparison
        if comparison.get("efficiency") is not None:
            paired = [r for r in left if r["replica"] in comparison["replicas"]]
            curve = np.mean([[m["novel_mse"] for m in r["metrics"]] for r in paired], axis=0)
            own = crossing(curve, float(curve[-1]))
            point = comparison["efficiency"]["point"]
            point["reference_self_crossing"] = own
            point["incremental_grids_saved"] = (
                own["matching_budget"] - point["matching_budget"]
                if own["status"] == point["status"] == "valid" else None)
    return dict(comparisons=comparisons, partial=partial, n_fresh_paths=len(rows))
