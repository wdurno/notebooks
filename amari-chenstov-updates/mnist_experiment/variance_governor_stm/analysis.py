"""Fix 1 contrasts reuse the established scalar sample-equivalence definitions."""

import numpy as np

from mnist_experiment.variance_governor.analysis import _comparison, paired_interval, crossing
from .config import POLICIES

CONTRASTS = (("F", "G"), ("F-ridge", "G-ridge"), ("F", "F-ridge"),
             ("G", "G-ridge"), ("F-ridge", "G"),
             *(("R", p) for p in POLICIES if p != "R"))


def analyze(records, *, draws=2000, seed=2026121821, partial=True):
    rows = [r for r in records if r["partition"] == "confirmation"]
    seen = set()
    for row in rows:
        key = row["policy"], row["replica"]
        if key in seen or row["policy"] not in POLICIES or not row.get("valid", True):
            raise ValueError("duplicate, unknown or invalid fresh trajectory")
        seen.add(key)
        if [m["n"] for m in row["metrics"]] != list(range(row["N"]+1)):
            raise ValueError("fresh trajectory is incomplete")
        if not all(np.isfinite(m[k]) and m[k] >= 0 for m in row["metrics"]
                   for k in ("novel_mse", "base_mse", "learning_seconds")):
            raise ValueError("invalid fresh scalar metrics")
    for replica in {r["replica"] for r in rows}:
        group=[r for r in rows if r["replica"]==replica]
        reference=group[0]
        for row in group[1:]:
            if (row["plan_hash"]!=reference["plan_hash"] or row["N"]!=reference["N"]
                    or any(row["metrics"][0][k]!=reference["metrics"][0][k] for k in ("novel_mse","base_mse"))
                    or [m["observations"] for m in row["metrics"]]!=[m["observations"] for m in reference["metrics"]]):
                raise ValueError("fresh conditions do not share data, initialization and clocks")
    if not partial and any(set(POLICIES) != {p for p,r in seen if r==replica}
                           for replica in {r for p,r in seen}):
        raise ValueError("incomplete fresh five-condition block")
    rng = np.random.default_rng(seed)
    comparisons = {f"{parent}->{treatment}": _comparison(
        [r for r in rows if r["policy"] == parent],
        [r for r in rows if r["policy"] == treatment], draws, rng)
        for parent,treatment in CONTRASTS}
    for (parent,treatment),comparison in zip(CONTRASTS,comparisons.values()):
        efficiency=comparison.get("efficiency")
        if efficiency is None:
            continue
        paired=[r for r in rows if r["policy"]==parent and r["replica"] in comparison["replicas"]]
        curve=np.mean([[m["novel_mse"] for m in r["metrics"]] for r in paired],axis=0)
        own=crossing(curve,float(curve[-1]))
        point=efficiency["point"]
        point["reference_self_crossing"]=own
        point["incremental_grids_saved"]=(own["matching_budget"]-point["matching_budget"]
            if own["status"]==point["status"]=="valid" else None)
    by_key = {(r["policy"],r["replica"]): r for r in rows}
    interactions = []
    for replica in sorted({r["replica"] for r in rows}):
        if all((p,replica) in by_key for p in ("F","G","F-ridge","G-ridge")):
            a = lambda p: by_key[p,replica]["novel_auc"]
            interactions.append(a("F")-a("G")-a("F-ridge")+a("G-ridge"))
    return dict(comparisons=comparisons, interaction=paired_interval(interactions),
                partial=partial, n_fresh_paths=len(rows))
