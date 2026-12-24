"""Lightweight Plan 20 inference from completed scalar artifacts only.

Risk is squared pixel error per landmark. Replicas, never checkpoints,
landmarks, or governor draws, are the uncertainty and resampling units.
Completion seals/checksums are verified by the caller's artifact store.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import math

import numpy as np

from . import PROTOCOL

SCHEMA_VERSION = 1
DEFAULT_SEED = 2026121720
POLICIES = ("A", "B", "C", "D", "Dense")
CONTRASTS = (("B", "D"), ("A", "C"), ("A", "B"), ("C", "D"), ("B", "Dense"))
DRIFT_FIELDS = ("u", "p", "blur", "sigma", "drift_strength", "group_index")
# Two-sided .95 Student critical values, df=1,...,30. No scipy dependency.
_T95 = (12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912,
        2.364624, 2.306004, 2.262157, 2.228139, 2.200985, 2.178813,
        2.160369, 2.144787, 2.131450, 2.119905, 2.109816, 2.100922,
        2.093024, 2.085963, 2.079614, 2.073873, 2.068658, 2.063899,
        2.059539, 2.055529, 2.051831, 2.048407, 2.045230, 2.042272)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}")
    return float(value)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)


def validate_records(records):
    """Flatten runner wrappers; reject corrupt records even in a partial view.

    Development may contain several ceilings and completed prefix horizons.
    Those are kept separate, never ranked against full-budget paths.
    """
    rows, seen, plans, paired = [], set(), {}, {}
    try:
        for raw in records:
            if not isinstance(raw, Mapping):
                raise ValueError("record must be a scalar mapping")
            row = {}
            for block in (raw.get("metadata", {}), raw.get("summary", {}),
                          {k: v for k, v in raw.items() if k not in ("metadata", "summary")}):
                if not isinstance(block, Mapping):
                    raise ValueError("metadata/summary must be mappings")
                for key, value in block.items():
                    if key in row and row[key] != value:
                        raise ValueError(f"conflicting record field: {key}")
                    row[key] = value
            if row.get("protocol", PROTOCOL) != PROTOCOL or row.get("schema_version", 1) != 1:
                raise ValueError("incompatible Plan 20 record protocol/schema")
            if row.get("status", "completed") not in ("completed", "complete") or row.get("valid", True) is not True:
                raise ValueError("only completed, numerically valid records may be analyzed")
            policy = row["policy"]
            if policy == "stm_dense_budget":
                policy = row["policy"] = "Dense"
            if policy not in POLICIES or row["partition"] not in ("development", "confirmation"):
                raise ValueError("unknown policy or partition")
            if type(row["replica"]) is not int or row["replica"] < 0:
                raise ValueError("replica must be a nonnegative integer")
            ceiling = row.get("ceiling")
            if ceiling is not None:
                _number(ceiling, "ceiling")
            metrics = row["metrics"]
            if not isinstance(metrics, list) or len(metrics) < 2:
                raise ValueError("complete n=0..N metrics required")
            N = row.get("N", row.get("target", len(metrics) - 1))
            if type(N) is not int or N < 1 or [m["n"] for m in metrics] != list(range(N + 1)):
                raise ValueError("complete unique ordered n=0..N metrics required")
            previous_o, previous_t = -1, -1.
            for m in metrics:
                if type(m["n"]) is not int or type(m["observations"]) is not int:
                    raise ValueError("n and observations must be integer grid counts")
                o, t = m["observations"], _number(m["learning_seconds"], "learning_seconds")
                if o < m["n"] or o <= previous_o or t < previous_t:
                    raise ValueError("nonmonotone observation/online clocks")
                for field in ("novel_mse", "base_mse"):
                    _number(m[field], field)
                for field in ("novel_accuracy1", "base_accuracy1"):
                    if field in m and _number(m[field], field) > 1:
                        raise ValueError("within-one-pixel fractions must be in [0,1]")
                previous_o, previous_t = o, t
            if metrics[0]["observations"] != 0 or metrics[0]["learning_seconds"] != 0:
                raise ValueError("n=0 must precede online exposure and work")
            expected = dict(novel_auc=float(np.mean([m["novel_mse"] for m in metrics[1:]])),
                            base_auc=float(np.mean([m["base_mse"] for m in metrics[1:]])),
                            frozen_novel_mse=metrics[0]["novel_mse"],
                            frozen_base_mse=metrics[0]["base_mse"],
                            learning_seconds=metrics[-1]["learning_seconds"])
            for field, value in expected.items():
                if not _close(_number(row[field], field), value):
                    raise ValueError(f"summary disagrees with complete metrics: {field}")
            _number(row["active_seconds"], "active_seconds")
            plan = row["plan_hash"]
            if not isinstance(plan, str) or not plan or row.get("pairing_id", plan) != plan:
                raise ValueError("missing/inconsistent plan_hash pairing provenance")
            owner = (row["partition"], row["replica"])
            if plans.setdefault(plan, owner) != owner:
                raise ValueError("independent replicas/partitions cannot reuse a data plan")
            identity = (*owner, policy, ceiling, N)
            if identity in seen:
                raise ValueError("duplicate policy/ceiling/replica trajectory")
            seen.add(identity)
            reference = paired.setdefault(owner, row)
            if reference["plan_hash"] != plan or any(not _close(row[k], reference[k]) for k in (
                    "frozen_base_mse", "frozen_novel_mse")):
                raise ValueError("unpaired plan_hash or initial risks")
            common = min(len(metrics), len(reference["metrics"]))
            for a, b in zip(metrics[:common], reference["metrics"][:common]):
                if a["observations"] != b["observations"]:
                    raise ValueError("unpaired total-grid clocks")
                for field in DRIFT_FIELDS:
                    if field in a or field in b:
                        if field not in a or field not in b or not _close(
                                _number(a[field], field), _number(b[field], field)):
                            raise ValueError(f"unpaired drift clock: {field}")
            rows.append({**row, "N": N})
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"malformed or incomplete Plan 20 record: {error}") from error
    return rows


def paired_interval(values, *, positive=True):
    """Nominal paired Student interval; fewer than three pairs have no CI."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("finite one-dimensional paired differences required")
    n = len(a)
    result = dict(mean=float(a.mean()) if n else None, ci=None, n_pairs=n,
                  values=a.tolist(), favorable_replicas=int(((a > 0) if positive else (a < 0)).sum()),
                  method="paired Student 95%", standard_error=None,
                  precision_warning="Fewer than three complete pairs; individual results only." if n < 3 else None)
    if n >= 3:
        df = n - 1
        z = 1.959963984540054
        critical = _T95[df - 1] if df <= 30 else (
            z + (z**3 + z)/(4*df) + (5*z**5 + 16*z**3 + 3*z)/(96*df**2)
            + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)/(384*df**3))
        se = float(a.std(ddof=1) / math.sqrt(n))
        result.update(standard_error=se, ci=[result["mean"] - critical*se, result["mean"] + critical*se])
    return result


def crossing(curve, target):
    """Unsmoothed last downward crossing sustained through the observed end."""
    y = np.asarray(curve, dtype=float)
    target = _number(target, "target")
    if y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("finite nonnegative n=0..N risk curve required")
    entries = [float(i + (y[i] - target)/(y[i] - y[i+1]))
               for i in range(len(y) - 1) if y[i] > target >= y[i+1]]
    status, budget = "valid", None
    if y[0] <= target:
        status = "target_already_met_at_initialization"
    elif y[-1] > target:
        status = "target_not_reached_at_observed_endpoint"
    else:
        budget = entries[-1]
        if budget < 1:
            status = "crossing_below_first_post_observation_checkpoint"
    return dict(status=status, matching_budget=budget, target_mse=target,
                downward_crossings=entries, multiple_crossings=len(entries) > 1,
                initial_mse=float(y[0]))


def _arrays(rows):
    return {k: np.asarray([[m[k] for m in r["metrics"]] for r in rows], dtype=float)
            for k in ("novel_mse", "base_mse", "observations", "learning_seconds")}


def _retention(row):
    rms = np.sqrt([m["base_mse"] for m in row["metrics"]])
    return float((rms[1:] - rms[0]).mean()), float(rms[-1] - rms[0])


def _match(parent, treatment, indices):
    mean = lambda a, k: a[k][indices].mean(axis=0)
    reference, risk = mean(parent, "novel_mse"), mean(treatment, "novel_mse")
    N, target = len(risk) - 1, float(reference[-1])
    point = crossing(risk, target)
    point.update(f=None, q=None, S=None, useful_target=bool(reference[0] > 0 and target <= .95*reference[0]),
                 parent_improvement_fraction=float(1-target/reference[0]) if reference[0] > 0 else None)
    if point["status"] != "valid":
        return point
    budget, clock = point["matching_budget"], np.arange(N + 1)
    seconds = float(np.interp(budget, clock, mean(treatment, "learning_seconds")))
    denominator = float(mean(parent, "learning_seconds")[-1])
    if seconds <= 0 or denominator <= 0:
        point["status"] = "invalid_online_time_denominator"
        return point
    f, q = 1-budget/N, seconds/denominator
    old = np.sqrt([np.interp(budget, clock, c) for c in treatment["base_mse"][indices]])
    old_parent = np.sqrt(parent["base_mse"][indices, -1])
    initial = np.sqrt(parent["base_mse"][indices, 0])
    point.update(f=float(f), q=float(q), S=float(f/q), saved_fraction=float(f),
                 learning_time_ratio=float(q), n_reference=N,
                 treatment_learning_seconds=seconds, parent_learning_seconds=denominator,
                 treatment_observations=float(np.interp(budget, clock, mean(treatment, "observations"))),
                 parent_observations=float(mean(parent, "observations")[-1]),
                 matched_old_rms_gap=float((old-old_parent).mean()),
                 matched_treatment_old_deterioration=float((old-initial).mean()),
                 parent_old_deterioration=float((old_parent-initial).mean()))
    return point


def _efficiency(parent_rows, treatment_rows, samples):
    parent, treatment = _arrays(parent_rows), _arrays(treatment_rows)
    n = len(parent_rows)
    point = _match(parent, treatment, np.arange(n))
    points = [_match(parent, treatment, draw) for draw in samples]
    statuses = dict(Counter(p["status"] for p in points))
    invalid = len(points) - statuses.get("valid", 0)
    eligible = n >= 3 and point["status"] == "valid" and invalid == 0
    ci = {k: np.quantile([p[k] for p in points], [.025, .975]).tolist()
          for k in ("matching_budget", "f", "q", "S", "matched_old_rms_gap")} if eligible else None
    pr, tr = np.asarray([_retention(r) for r in parent_rows]), np.asarray([_retention(r) for r in treatment_rows])
    average_gap, end_gap = (tr-pr).mean(axis=0)
    matched = point.get("matched_old_rms_gap")
    retention_ok = (matched is not None and abs(matched) <= .10 and abs(average_gap) <= .10
                    and abs(end_gap) <= .10 and tr.max() <= .50
                    and point.get("matched_treatment_old_deterioration", math.inf) <= .50)
    qualified = bool(eligible and point["useful_target"] and retention_ok and point.get("f", 0) > 0)
    return dict(n_pairs=n, point=point, bootstrap=dict(draws=len(points), invalid=invalid,
                statuses=statuses, multiple_crossing_draws=sum(p["multiple_crossings"] for p in points), ci=ci,
                interval_status="available" if eligible else "withheld: sparse pairs or unsupported inverse draws"),
                full_budget_old_average_rms_gap=float(average_gap), full_budget_old_endpoint_rms_gap=float(end_gap),
                retention_within_working_tolerance=bool(retention_ok), qualified_saving=qualified,
                qualification="Exploratory working-tolerance check, not a retention equivalence test.",
                equal_budget_online_time_ratio=float(treatment["learning_seconds"][:, -1].mean()
                    / parent["learning_seconds"][:, -1].mean()) if parent["learning_seconds"][:, -1].mean() > 0 else None)


def _comparison(parent_rows, treatment_rows, draws, rng):
    p = {r["replica"]: r for r in parent_rows}
    t = {r["replica"]: r for r in treatment_rows}
    replicas = sorted(p.keys() & t.keys())
    result = dict(n_pairs=len(replicas), replicas=replicas, parent_only=sorted(p.keys()-t.keys()),
                  treatment_only=sorted(t.keys()-p.keys()), auc_gain=paired_interval([]),
                  old_average_rms_gap=paired_interval([]), old_endpoint_rms_gap=paired_interval([]),
                  efficiency=None)
    if not replicas:
        result["status"] = "no_complete_pairs"
        return result
    p, t = [p[r] for r in replicas], [t[r] for r in replicas]
    gain = [a["novel_auc"]-b["novel_auc"] for a, b in zip(p, t)]
    gaps = np.asarray([_retention(b) for b in t])-np.asarray([_retention(a) for a in p])
    result.update(status="available", auc_gain=paired_interval(gain),
                  old_average_rms_gap=paired_interval(gaps[:, 0], positive=False),
                  old_endpoint_rms_gap=paired_interval(gaps[:, 1], positive=False))
    samples = rng.integers(len(replicas), size=(draws, len(replicas)))
    result["auc_gain"]["bootstrap_ci"] = (np.quantile(np.asarray(gain)[samples].mean(axis=1), [.025, .975]).tolist()
                                                if len(replicas) >= 3 else None)
    result["efficiency"] = _efficiency(p, t, samples)
    result["per_replica"] = [dict(replica=r, auc_gain=float(g), old_average_rms_gap=float(a),
                                  old_endpoint_rms_gap=float(e)) for r, g, (a, e) in zip(replicas, gain, gaps)]
    result["paired_curves"] = {"n": list(range(p[0]["N"]+1)), **{
        role: {field: values.mean(axis=0).tolist() for field, values in _arrays(rows).items()}
        for role, rows in (("parent", p), ("treatment", t))}}
    return result


def _context(rows, draws, rng, partial):
    variants = defaultdict(list)
    for r in rows:
        variants[r["policy"], r.get("ceiling")].append(r)
    if not partial:
        for replica in {r["replica"] for r in rows}:
            missing = set(POLICIES[:4]) - {r["policy"] for r in rows if r["replica"] == replica}
            if missing:
                raise ValueError(f"incomplete A-D replica {replica}: {sorted(missing)}; use partial=True")
    curves, summaries = {}, {}
    for (policy, ceiling), group in sorted(variants.items(), key=lambda x: str(x[0])):
        key = policy if sum(p == policy for p, _ in variants) == 1 else f"{policy}@{ceiling}"
        group = sorted(group, key=lambda r: r["replica"])
        arrays = _arrays(group)
        curves[key] = dict(policy=policy, ceiling=ceiling, n=list(range(group[0]["N"]+1)),
                           replicas=[r["replica"] for r in group], n_replicas=len(group),
                           **{k: v.mean(axis=0).tolist() for k, v in arrays.items()})
        summaries[key] = dict(policy=policy, ceiling=ceiling, n_replicas=len(group),
            novel_auc=float(np.mean([r["novel_auc"] for r in group])),
            frozen_novel_mse=float(arrays["novel_mse"][:, 0].mean()),
            endpoint_novel_mse=float(arrays["novel_mse"][:, -1].mean()),
            endpoint_novel_rms=float(np.sqrt(arrays["novel_mse"][:, -1]).mean()),
            old_average_deterioration=float(np.mean([_retention(r)[0] for r in group])),
            old_endpoint_deterioration=float(np.mean([_retention(r)[1] for r in group])),
            learning_seconds=float(arrays["learning_seconds"][:, -1].mean()),
            active_seconds=float(np.mean([r["active_seconds"] for r in group])))
        for field in ("novel_accuracy1", "base_accuracy1"):
            if all(field in r["metrics"][-1] for r in group):
                summaries[key][field] = float(np.mean([r["metrics"][-1][field] for r in group]))
    contrasts, efficiency = {}, {}
    for parent, treatment in (*CONTRASTS, ("A", "D")):
        pg = [(k, v) for k, v in variants.items() if k[0] == parent]
        tg = [(k, v) for k, v in variants.items() if k[0] == treatment]
        combinations = [(pk, pr, tk, tr) for pk, pr in pg for tk, tr in tg]
        if not combinations:
            combinations = [(pk, pr, tk, tr) for pk, pr in (pg or [((parent, None), [])])
                            for tk, tr in (tg or [((treatment, None), [])])]
        for pk, pr, tk, tr in combinations:
            key = f"{parent}->{treatment}"
            if len(combinations) > 1:
                key += f"@{pk[1]},{tk[1]}"
            comparison = _comparison(pr, tr, draws, rng)
            comparison.update(parent=parent, treatment=treatment, parent_ceiling=pk[1], treatment_ceiling=tk[1])
            if (parent, treatment) in CONTRASTS:
                contrasts[key] = comparison
            if (parent, treatment) in (("B", "D"), ("A", "C"), ("A", "B"), ("A", "D")):
                efficiency[key] = comparison["efficiency"]
    return dict(curves=curves, summaries=summaries, contrasts=contrasts, efficiency=efficiency,
                n_records=len(rows), replicas=sorted({r["replica"] for r in rows}))


def analyze(records, draws=2000, seed=DEFAULT_SEED, partial=False):
    """Return JSON-safe inference, using each contrast's complete pair intersection.

    Confirmation is exposed at the top level; development horizons/ceilings stay
    separately labeled in ``development``. ``partial`` permits missing paths,
    never corrupt checkpoints or incompatible provenance.
    """
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0 or type(partial) is not bool:
        raise ValueError("positive integer draws, nonnegative integer seed, boolean partial required")
    rows = validate_records(records)
    confirmation = [r for r in rows if r["partition"] == "confirmation"]
    if len({r["N"] for r in confirmation}) > 1:
        raise ValueError("confirmation horizons must agree")
    for policy in POLICIES:
        if len({r.get("ceiling") for r in confirmation if r["policy"] == policy}) > 1:
            raise ValueError("confirmation must use one frozen ceiling per policy")
    rng = np.random.default_rng(seed)
    result = _context(confirmation, draws, rng, partial)
    development = {}
    for N in sorted({r["N"] for r in rows if r["partition"] == "development"}):
        development[str(N)] = _context([r for r in rows if r["partition"] == "development" and r["N"] == N],
                                       draws, rng, True)
    result.update(protocol=PROTOCOL, schema_version=SCHEMA_VERSION, draws=draws, seed=seed,
                  partial=partial, development=development,
                  uncertainty_unit="complete paired replica trajectory",
                  warnings=["Exploratory multi-comparison evidence; no familywise confirmatory claim.",
                            "True neural-network estimator bias is not identified."])
    if partial:
        result["warnings"].append("Live partial evidence: complete pair intersections can differ by contrast.")
    return result
