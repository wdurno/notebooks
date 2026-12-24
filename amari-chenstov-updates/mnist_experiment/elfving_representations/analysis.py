"""Plan 21 scalar analysis. The caller verifies artifact completion seals."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import math

import numpy as np

from mnist_experiment.variance_governor.analysis import (
    DRIFT_FIELDS, _arrays, _close, _number, _retention, crossing, paired_interval,
)

from . import PROTOCOL

ARMS = tuple("ABCDEFG")
PRIMARY = (("A", "E"), ("A", "F"), ("D", "E"), ("G", "F"))
SECONDARY = (("A", "B"), ("A", "C"), ("A", "D"), ("A", "G"),
             ("B", "E"), ("C", "E"), ("B", "F"), ("C", "F"))
DEFAULT_SEED = 20261221
OLD_GAP, OLD_CAP = .10, .50


def _variant(row):
    return row["arm"], row.get("strength"), row.get("k")


def _shared_inputs(left, right):
    for a, b in zip(left["metrics"], right["metrics"]):
        if a["observations"] != b["observations"]:
            raise ValueError("unpaired total-grid clocks")
        for key in DRIFT_FIELDS:
            if (key in a or key in b) and (
                key not in a or key not in b or not _close(a[key], b[key])
            ):
                raise ValueError(f"unpaired drift clock: {key}")
    # Output of a fit, including iterations, timing, and conditioning, is not paired.
    for a, b in zip(left.get("fits", []), right.get("fits", [])):
        for key in ("step", "n", "observations", "seed", "selected_replay_ids"):
            if key in a and key in b and a[key] != b[key]:
                raise ValueError(f"unpaired fit input: {key}")


def validate_records(records):
    """Normalize grid-runner summaries without requiring common fitted assets."""
    rows, seen, plan_owners, asset_owners = [], set(), {}, {}
    blocks = defaultdict(list)
    hashes = defaultdict(dict)
    try:
        for raw in records:
            if not isinstance(raw, Mapping) or not isinstance(raw.get("summary"), Mapping):
                raise ValueError("record and summary must be mappings")
            row = dict(raw["summary"])
            for key, value in raw.items():
                if key == "summary":
                    continue
                if key != "protocol" and key in row and row[key] != value:
                    raise ValueError(f"conflicting record and summary field: {key}")
                row[key] = value
            if (raw.get("protocol", PROTOCOL) != PROTOCOL
                    or row.get("schema_version", 1) != 1 or row.get("valid", True) is not True
                    or row.get("status", "completed") not in ("complete", "completed")):
                raise ValueError("incompatible schema or invalid/incomplete trajectory")
            arm, partition, replica = row["arm"], row["partition"], row["replica"]
            if arm not in ARMS or partition not in ("development", "confirmation"):
                raise ValueError("unknown Plan 21 arm or partition")
            if type(replica) is not int or replica < 0:
                raise ValueError("replica must be a nonnegative integer")
            for key in ("strength", "k"):
                if row.get(key) is not None:
                    _number(row[key], key)
            _number(row["init_seconds"], "init_seconds")
            for key in ("active_seconds", "peak_vram_bytes", "peak_host_bytes"):
                if row.get(key) is not None:
                    _number(row[key], key)
            if row.get("diagnostics") is not None and not isinstance(row["diagnostics"], Mapping):
                raise ValueError("diagnostics must be a mapping")
            if "fits" in row and (not isinstance(row["fits"], list)
                                  or not all(isinstance(f, Mapping) for f in row["fits"])):
                raise ValueError("fits must be a list of mappings")
            metrics = row["metrics"]
            if not isinstance(metrics, list) or len(metrics) < 2:
                raise ValueError("complete n=0..N metrics required")
            N = len(metrics) - 1
            for key in ("target", "N"):
                if key in row and (type(row[key]) is not int or row[key] != N):
                    raise ValueError(f"{key} disagrees with n=0..N metrics")
            previous_o, previous_t = -1, 0.
            for n, metric in enumerate(metrics):
                o = metric["observations"]
                t = _number(metric["learning_seconds"], "learning_seconds")
                if type(metric["n"]) is not int or metric["n"] != n:
                    raise ValueError("complete unique ordered n=0..N metrics required")
                if type(o) is not int or o < n or o <= previous_o or t < previous_t:
                    raise ValueError("nonmonotone observation/online clocks")
                for field in ("novel_mse", "base_mse", *DRIFT_FIELDS):
                    if field in ("novel_mse", "base_mse") or field in metric:
                        _number(metric[field], field)
                for field in ("novel_accuracy1", "base_accuracy1"):
                    if field in metric and _number(metric[field], field) > 1:
                        raise ValueError("within-one-pixel fractions must be in [0,1]")
                previous_o, previous_t = o, t
            if metrics[0]["observations"] != 0 or metrics[0]["learning_seconds"] != 0:
                raise ValueError("n=0 must precede online exposure and work")
            expected = dict(novel_auc=float(np.mean([m["novel_mse"] for m in metrics[1:]])),
                            base_auc=float(np.mean([m["base_mse"] for m in metrics[1:]])),
                            frozen_novel_mse=metrics[0]["novel_mse"],
                            frozen_base_mse=metrics[0]["base_mse"],
                            observations=previous_o, learning_seconds=previous_t)
            for key, value in expected.items():
                if key in row and not _close(_number(row[key], key), value):
                    raise ValueError(f"summary disagrees with complete metrics: {key}")
            row.update(expected, N=N)
            owner = partition, replica
            variant = _variant(row)
            identity = (*owner, *variant, N)
            if identity in seen:
                raise ValueError("duplicate arm/strength/k/replica/horizon trajectory")
            for key in ("plan_hash", "data_hash", "data_hashes", "pairing_id",
                        *(k for k in row if k.endswith("_data_hash"))):
                value = row.get(key)
                if value is not None and hashes[owner].setdefault(key, value) != value:
                    raise ValueError(f"unpaired {key}")
            plan, asset = row.get("plan_hash"), row.get("asset_id")
            for key, value in (("plan_hash", plan), ("asset_id", asset)):
                if value is not None and (not isinstance(value, str) or not value):
                    raise ValueError(f"invalid {key}")
            if plan is not None and plan_owners.setdefault(plan, owner) != owner:
                raise ValueError("independent replicas/partitions cannot reuse a data plan")
            if asset is not None and asset_owners.setdefault(asset, (*owner, *variant)) != (*owner, *variant):
                raise ValueError("reused fitted asset across arms, variants or replicas")
            for earlier in blocks[owner]:
                _shared_inputs(earlier, row)
                if _variant(earlier) == variant:
                    if asset is not None and earlier.get("asset_id") not in (None, asset):
                        raise ValueError("development continuation changed fitted asset")
                    for a, b in zip(earlier["metrics"], metrics):
                        if any(not _close(a[key], b[key]) for key in ("base_mse", "novel_mse", "learning_seconds")):
                            raise ValueError("development continuation changed the sealed prefix")
            blocks[owner].append(row)
            seen.add(identity)
            rows.append(row)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError(f"malformed or incomplete Plan 21 record: {error}") from error
    return rows


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _match(parent, treatment, parent_init, treatment_init, indices):
    def mean(arrays, key):
        return arrays[key][indices].mean(axis=0)

    reference, risk = mean(parent, "novel_mse"), mean(treatment, "novel_mse")
    N, target = len(risk) - 1, float(reference[-1])
    point, own = crossing(risk, target), crossing(reference, target)
    budget, self_budget = point["matching_budget"], own["matching_budget"]
    denominator = float(mean(parent, "learning_seconds")[-1])
    init_a, init_b = float(treatment_init[indices].mean()), float(parent_init[indices].mean())
    clocks = np.arange(N + 1)
    point.update(f=None, q=None, S=None, incremental_grids_saved=None, deployment_time_ratio=None,
                 useful_target=bool(reference[0] > 0 and target <= .95 * reference[0]),
                 parent_improvement_fraction=float(1 - target / reference[0]) if reference[0] else None,
                 n_reference=N, reference_self_crossing=own, parent_learning_seconds=denominator,
                 treatment_init_seconds=init_a, parent_init_seconds=init_b,
                 parent_observations=float(mean(parent, "observations")[-1]),
                 treatment_learning_seconds_at_full_budget=float(mean(treatment, "learning_seconds")[-1]),
                 treatment_observations=None)
    if budget is not None:
        point["treatment_observations"] = float(np.interp(budget, clocks, mean(treatment, "observations")))
    if point["status"] != "valid":
        return point
    if own["status"] == "valid":
        point["incremental_grids_saved"] = self_budget - budget
    seconds = float(np.interp(budget, clocks, mean(treatment, "learning_seconds")))
    old_a = np.sqrt([np.interp(budget, clocks, c) for c in treatment["base_mse"][indices]])
    old_b = np.sqrt(parent["base_mse"][indices, -1])
    h_a = old_a - np.sqrt(treatment["base_mse"][indices, 0])
    h_b = old_b - np.sqrt(parent["base_mse"][indices, 0])
    point.update(treatment_learning_seconds=seconds,
                 matched_old_rms_gap=float((old_a - old_b).mean()),
                 matched_old_deterioration_gap=float((h_a - h_b).mean()),
                 matched_treatment_old_deterioration=float(h_a.mean()),
                 matched_treatment_max_old_deterioration=float(h_a.max()),
                 parent_old_deterioration=float(h_b.mean()),
                 deployment_time_ratio=_ratio(init_a + seconds, init_b + denominator))
    if seconds <= 0 or denominator <= 0:
        point["status"] = "invalid_online_time_denominator"
        return point
    f, q = 1 - budget / N, seconds / denominator
    point.update(f=float(f), q=float(q), S=float(f / q))
    return point


def _percentile(values):
    return np.quantile(values, [.025, .975]).tolist()


def _efficiency(parent, treatment, parent_init, treatment_init, samples, gaps, treatment_h):
    n = len(parent_init)
    point = _match(parent, treatment, parent_init, treatment_init, np.arange(n))
    points = [_match(parent, treatment, parent_init, treatment_init, draw) for draw in samples]
    statuses = dict(Counter(p["status"] for p in points))
    reference_statuses = dict(Counter(p["reference_self_crossing"]["status"] for p in points))
    inverse_ok = lambda p: p["status"] == p["reference_self_crossing"]["status"] == "valid"
    invalid = sum(not inverse_ok(p) for p in points)
    eligible = n >= 3 and inverse_ok(point) and invalid == 0
    fields = ("matching_budget", "incremental_grids_saved", "treatment_observations", "f", "q", "S",
              "deployment_time_ratio", "matched_old_rms_gap", "matched_old_deterioration_gap")
    ci = {k: _percentile([p[k] for p in points]) for k in fields} if eligible else None
    if ci is not None:
        ci["reference_matching_budget"] = _percentile([p["reference_self_crossing"]["matching_budget"] for p in points])

    retention_ok = (abs(point.get("matched_old_rms_gap", math.inf)) <= OLD_GAP
                    and abs(point.get("matched_old_deterioration_gap", math.inf)) <= OLD_GAP
                    and point.get("matched_treatment_max_old_deterioration", math.inf) <= OLD_CAP
                    and _retention_excess(gaps, treatment_h) == 0
                    and all(abs(gaps[k]["mean"]) <= OLD_GAP
                            for k in ("old_average_absolute_rms_gap", "old_endpoint_absolute_rms_gap")))
    reasons = []
    if not eligible:
        reasons.append("sparse pairs or unsupported inverses")
    if not point["useful_target"]:
        reasons.append("reference improved less than 5%")
    if not retention_ok:
        reasons.append("old-panel comparability not supported")
    if point["f"] is None or point["f"] <= 0:
        reasons.append("no positive full-budget saving")
    delta = point["incremental_grids_saved"]
    return dict(n_pairs=n, point=point, qualified_saving=not reasons, qualification_reasons=reasons,
                retention_within_working_tolerance=retention_ok,
                incremental_saving_positive=None if delta is None else delta > 0,
                equal_budget_online_time_ratio=_ratio(point["treatment_learning_seconds_at_full_budget"],
                                                       point["parent_learning_seconds"]),
                bootstrap=dict(draws=len(points), invalid=invalid, statuses=statuses,
                               reference_statuses=reference_statuses, ci=ci,
                               multiple_crossing_draws=sum(p["multiple_crossings"] or
                                   p["reference_self_crossing"]["multiple_crossings"] for p in points),
                               interval_status="available" if eligible else "withheld: sparse pairs or unsupported inverses"))


def _retention_excess(gaps, treatment_h):
    return max(0., abs(gaps["old_average_rms_gap"]["mean"]) - OLD_GAP,
               abs(gaps["old_endpoint_rms_gap"]["mean"]) - OLD_GAP, float(treatment_h.max()) - OLD_CAP)


def _comparison(parent_rows, treatment_rows, draws, rng, *, inverse):
    left = {r["replica"]: r for r in parent_rows}
    right = {r["replica"]: r for r in treatment_rows}
    replicas = sorted(left.keys() & right.keys())
    n = len(replicas)
    result = dict(n_pairs=n, replicas=replicas, parent_only=sorted(left.keys() - right.keys()),
                  treatment_only=sorted(right.keys() - left.keys()), efficiency=None)
    if not replicas:
        return dict(result, status="no_complete_pairs", auc_gain=paired_interval([]))
    p, t = [left[r] for r in replicas], [right[r] for r in replicas]
    parent, treatment = _arrays(p), _arrays(t)
    p_novel, t_novel = parent["novel_mse"], treatment["novel_mse"]
    auc_gain = p_novel[:, 1:].mean(axis=1) - t_novel[:, 1:].mean(axis=1)
    transfer = p_novel[:, 0] - t_novel[:, 0]
    p_rms, t_rms = np.sqrt(parent["base_mse"]), np.sqrt(treatment["base_mse"])
    h = np.array([_retention(row) for row in t])
    h_gap = h - np.array([_retention(row) for row in p])
    abs_gap = t_rms - p_rms
    effects = dict(auc_gain=auc_gain, initial_transfer=transfer, improvement_difference=auc_gain - transfer,
                   endpoint_novel_gain=p_novel[:, -1] - t_novel[:, -1],
                   old_average_rms_gap=h_gap[:, 0], old_endpoint_rms_gap=h_gap[:, 1],
                   old_initial_absolute_rms_gap=abs_gap[:, 0],
                   old_average_absolute_rms_gap=abs_gap[:, 1:].mean(axis=1),
                   old_endpoint_absolute_rms_gap=abs_gap[:, -1])
    samples = rng.integers(n, size=(draws, n))
    for key, values in effects.items():
        result[key] = paired_interval(values, positive=not key.startswith("old_"))
        result[key]["bootstrap_ci"] = _percentile(values[samples].mean(axis=1)) if n >= 3 else None
    excess = _retention_excess(result, h)
    init_a, init_b = (np.asarray([r["init_seconds"] for r in rows], dtype=float) for rows in (t, p))
    result.update(status="available", retention_screen=dict(matched=excess == 0, max_excess=excess),
                  absolute_old_gap_warning=any(abs(result[k]["mean"]) > OLD_GAP
                                              for k in effects if "absolute" in k),
                  per_replica=[dict(replica=r, **{k: float(v[i]) for k, v in effects.items()})
                               for i, r in enumerate(replicas)],
                  paired_curves={"n": list(range(p[0]["N"] + 1)), **{
                      role: {**{k: v.mean(axis=0).tolist() for k, v in a.items()},
                             "old_rms": rms.mean(axis=0).tolist()}
                      for role, a, rms in (("parent", parent, p_rms), ("treatment", treatment, t_rms))}})
    if inverse:
        result["efficiency"] = _efficiency(parent, treatment, init_b, init_a, samples, result, h)
    return result


def _label(variant, groups):
    arm, strength, k = variant
    return arm if sum(v[0] == arm for v in groups) == 1 else f"{arm}@{strength},{k}"


def _context(rows, draws, rng, *, fresh):
    groups, summaries, curves = defaultdict(list), {}, {}
    for row in sorted(rows, key=lambda r: (str(_variant(r)), r["replica"])):
        groups[_variant(row)].append(row)
    for variant, group in groups.items():
        key = _label(variant, groups)
        array = _arrays(group)
        novel, old = array["novel_mse"], np.sqrt(array["base_mse"])
        h = old - old[:, :1]
        meta = dict(arm=variant[0], strength=variant[1], k=variant[2], n_replicas=len(group),
                    replicas=[r["replica"] for r in group])
        curves[key] = dict(**meta, n=list(range(group[0]["N"] + 1)), old_rms=old.mean(axis=0).tolist(),
                           old_deterioration=h.mean(axis=0).tolist(),
                           **{k: v.mean(axis=0).tolist() for k, v in array.items()})
        summaries[key] = dict(**meta, novel_auc=float(novel[:, 1:].mean()),
                              frozen_novel_mse=float(novel[:, 0].mean()), endpoint_novel_mse=float(novel[:, -1].mean()),
                              endpoint_novel_rms=float(np.sqrt(novel[:, -1]).mean()),
                              initial_old_rms=float(old[:, 0].mean()), average_old_rms=float(old[:, 1:].mean()),
                              endpoint_old_rms=float(old[:, -1].mean()), old_average_deterioration=float(h[:, 1:].mean()),
                              old_endpoint_deterioration=float(h[:, -1].mean()),
                              init_seconds=float(np.mean([r["init_seconds"] for r in group])),
                              learning_seconds=float(array["learning_seconds"][:, -1].mean()))
        for field in ("novel_accuracy1", "base_accuracy1"):
            if all(field in r["metrics"][-1] for r in group):
                summaries[key][field] = float(np.mean([r["metrics"][-1][field] for r in group]))
    contrasts = {}
    pairs = (*PRIMARY, *SECONDARY) if fresh else (*(("A", a) for a in ARMS[1:]), ("G", "F"))
    for parent, arm in pairs:
        left = [v for v in groups if v[0] == parent] or [(parent, None, None)]
        right = [v for v in groups if v[0] == arm] or [(arm, None, None)]
        for p in left:
            for t in right:
                if not fresh and (parent, arm) == ("G", "F") and (p[1] is None or p[1] != t[1]):
                    continue
                name = f"{_label(p, left)}->{_label(t, right)}"
                result = _comparison(groups.get(p, []), groups.get(t, []), draws, rng,
                                     inverse=fresh and ((parent, arm) in PRIMARY or parent == "A"))
                contrasts[name] = dict(result, parent=parent, treatment=arm, parent_strength=p[1],
                                       treatment_strength=t[1], parent_k=p[2], treatment_k=t[2])
    replicas = sorted({r["replica"] for r in rows})
    complete = sorted(set.intersection(*(set(s["replicas"]) for s in summaries.values()))) if (
        fresh and len(summaries) == len(ARMS)) else []
    return dict(curves=curves, summaries=summaries, contrasts=contrasts, n_records=len(rows),
                replicas=replicas, complete_blocks=complete, N=rows[0]["N"] if rows else None,
                efficiency={k: c["efficiency"] for k, c in contrasts.items()
                            if fresh and ((c["parent"], c["treatment"]) in PRIMARY or c["parent"] == "A")})


def analyze(records, *, partial=True, draws=2000):
    """Return JSON-safe confirmation results and separate development horizons.

    Pair intersections are contrast-specific. ``partial=False`` requires every
    observed confirmation block to have A-G; the planned count lives in status.
    """
    if type(partial) is not bool or type(draws) is not int or draws < 1:
        raise ValueError("boolean partial and positive integer draws required")
    rows = validate_records(records)
    fresh = [r for r in rows if r["partition"] == "confirmation"]
    dev = [r for r in rows if r["partition"] == "development"]
    if len({r["N"] for r in fresh}) > 1:
        raise ValueError("confirmation horizons must agree")
    if any(len({_variant(r) for r in fresh if r["arm"] == arm}) > 1 for arm in ARMS):
        raise ValueError("confirmation must use one frozen strength/k per arm")
    if not partial:
        for replica in {r["replica"] for r in fresh}:
            if {r["arm"] for r in fresh if r["replica"] == replica} != set(ARMS):
                raise ValueError(f"incomplete A-G confirmation block {replica}")
    rng = np.random.default_rng(DEFAULT_SEED)
    result = _context(fresh, draws, rng, fresh=True)
    development = {str(N): _context([r for r in dev if r["N"] == N], draws, rng, fresh=False)
                   for N in sorted({r["N"] for r in dev})}
    return dict(result, protocol=PROTOCOL, schema_version=1, development=development, partial=partial,
                draws=draws, seed=DEFAULT_SEED, uncertainty_unit="complete paired replica trajectory",
                warnings=["Exploratory multi-contrast evidence; no familywise confirmatory claim."])
