"""Frozen physical readouts and same-history counterfactuals for Plan 23."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import combinations
import math

import numpy as np

from numerical_experiment.picar_creativity.environment import CONTACT_KINDS
from src.robotics.curriculum import BARRIER_HALF_LENGTH, VEHICLE_HALF_LENGTH
from src.robotics.protocol import Control
from src.robotics.spatial_curriculum import OUTER_HALF_WIDTH_M

from .data import _CameraBackend, _labels, _sim_config


PROBE_BUDGETS = (32, 64, 128, 256, 512, 1024)
LABELS = ("blocked", "bearing", "distance", "clearance", "recent_heading", "contact3")
BRANCH_NAMES = ("straight", "left", "right", "reverse")
BRANCH_HORIZONS = (1, 3, 5)
BRANCH_END_REASONS = ("none", "success", "collision", "deadline")
BRANCH_SCENARIOS = ("approach", "stuck", "reacquisition")
BRANCH_GEOMETRY = ("x_m", "y_m", "yaw_rad", "bearing_rad", "distance_m", "clearance_m",
                   "blocked", "passed_barrier")


def _layouts(values):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iuUS":
        raise ValueError("layout IDs must be a one-dimensional integer or string array")
    return values.astype(str)


def nested_probe_order(layout, seed=0):
    """One random row per layout per round, without replacement or label access."""
    layout = _layouts(layout)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(rows).tolist() for rows in _groups(layout).values()]
    out = []
    while groups:
        for k in rng.permutation(len(groups)):
            out.append(groups[k].pop())
        groups = [rows for rows in groups if rows]
    return np.asarray(out, dtype=np.int64)


def _groups(layout):
    groups = {}
    for i, key in enumerate(layout.tolist()):
        groups.setdefault(key, []).append(i)
    return groups


def _design(train, test):
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-12] = 1.
    train, test = (train - mean) / scale, (test - mean) / scale
    if train.shape[1] > len(train):
        import torch

        # A representer basis from the drawn training rows keeps wide frozen
        # features in the exact linear readout family (up to Gram roundoff).
        gram = train @ train.T
        gram.flat[::len(train) + 1] += max(1., float(np.max(gram))) * 1e-12
        basis = np.linalg.cholesky(gram)
        test = torch.linalg.solve_triangular(torch.from_numpy(basis),
                                             torch.from_numpy(train @ test.T), upper=False).numpy().T
        train = basis
    return train, test


def _ridge(train, target, test, regularization):
    center = train.mean(axis=0)
    train = train - center
    mean = target.mean(axis=0)
    penalty = len(train) * regularization
    if train.shape[1] <= len(train):
        gram = train.T @ train
        gram.flat[::len(gram) + 1] += penalty
        coef = np.linalg.solve(gram, train.T @ (target - mean))
    else:
        gram = train @ train.T
        gram.flat[::len(gram) + 1] += penalty
        coef = train.T @ np.linalg.solve(gram, target - mean)
    return (test - center) @ coef + mean


def _logistic(train, target, test, regularization, prevalence):
    import torch
    from torch.nn import functional as F

    if np.all(target == target[0]):
        return np.full(len(test), math.log(prevalence / (1. - prevalence)))
    center = train.mean(axis=0)
    x, y = torch.from_numpy(train - center), torch.from_numpy(target)
    w = torch.zeros(train.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.tensor(math.log(prevalence / (1. - prevalence)), dtype=torch.float64, requires_grad=True)
    optim = torch.optim.LBFGS([w, b], max_iter=80, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-8, tolerance_change=1e-10)

    def closure():
        optim.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w + b, y) + .5 * regularization * w.square().sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optim.step(closure)
    return (test - center) @ w.detach().numpy() + b.item()


def _layout_mean(values, groups):
    return float(np.mean([values[rows].mean() for rows in groups.values()])) if groups else None


def _auroc(target, score, groups):
    """Weighted Mann-Whitney statistic; each whole layout has unit weight."""
    if len(np.unique(target)) != 2:
        return None
    weights = np.zeros(len(target))
    for rows in groups.values():
        weights[rows] = 1. / len(rows)
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(score[order]))]
    positive = np.add.reduceat((weights * target)[order], starts)
    negative = np.add.reduceat((weights * (1 - target))[order], starts)
    return float(positive @ (np.cumsum(negative) - .5 * negative) / (positive.sum() * negative.sum()))


def _binary(target, logits, prevalence, layout):
    groups = _groups(layout)
    base = None if prevalence is None else np.full(len(target), math.log(prevalence / (1. - prevalence)))

    def loss(score):
        return None if score is None else np.logaddexp(0., (1. - 2. * target) * score)

    losses, baseline = loss(logits), loss(base)
    records = {key: {"log_loss": None if losses is None else float(losses[rows].mean()),
                     "prevalence_log_loss": None if baseline is None else float(baseline[rows].mean()),
                     "n": len(rows), "positives": int(target[rows].sum())}
               for key, rows in groups.items()}
    return {"n": len(target), "layouts": len(groups), "positives": int(target.sum()),
            "negatives": int(len(target) - target.sum()), "prevalence": _layout_mean(target, groups),
            "train_prevalence": prevalence,
            "log_loss": None if losses is None else _layout_mean(losses, groups),
            "accuracy": None if logits is None else _layout_mean((logits >= 0) == target, groups),
            "auroc": None if logits is None else _auroc(target, logits, groups),
            "prevalence_log_loss": None if baseline is None else _layout_mean(baseline, groups),
            "prevalence_accuracy": None if base is None else _layout_mean((base >= 0) == target, groups),
            "prevalence_auroc": None if base is None else _auroc(target, base, groups)}, records


def _regression(errors, layout, metric):
    groups = _groups(layout)
    return {"n": len(layout), "layouts": len(groups),
            metric: None if errors is None else _layout_mean(errors, groups)}


def _panel_tags(values, size, *, binary=False):
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if (values.shape != (size,) or np.isinf(values).any()
            or np.any((values < 0) | (values > 1))
            or (binary and np.any(np.isfinite(values) & (values != 0) & (values != 1)))):
        raise ValueError("invalid evaluation panel tags")
    return values


def probe_curves(train_x, train_y, train_layout, test_x, test_y, test_layout,
                 budgets=PROBE_BUDGETS, seed=0, *, regularization=.1, test_visible=None,
                 test_difficulty=None, test_fully_obstructed=None):
    """Fit fixed L2 mean-loss readouts using only the drawn labels and features.

    Columns are blocked, bearing (vehicle-relative rad), distance (m), clearance
    (m), recent heading change (rad), contact within 3 s under fixed forward.
    NaNs omit labels, not draws. Optional held-out tags affect reporting only.
    """
    tx, vx = (np.asarray(x) for x in (train_x, test_x))
    ty, vy = (np.asarray(y, dtype=np.float64) for y in (train_y, test_y))
    tl, vl = _layouts(train_layout), _layouts(test_layout)
    if (tx.ndim != 2 or vx.ndim != 2 or not tx.shape[1] or tx.shape[1] != vx.shape[1]
            or ty.shape != (len(tx), len(LABELS)) or vy.shape != (len(vx), len(LABELS))
            or len(tl) != len(tx) or len(vl) != len(vx)):
        raise ValueError("incompatible probe feature, label or layout shapes")
    if set(tl) & set(vl):
        raise ValueError("probe fitting and evaluation layout families must be disjoint")
    if not np.isfinite(tx).all() or not np.isfinite(vx).all() or np.isinf(ty).any() or np.isinf(vy).any():
        raise ValueError("features must be finite; only NaN denotes a missing label")
    for y in (ty[:, (0, 5)], vy[:, (0, 5)]):
        if np.any(np.isfinite(y) & (y != 0) & (y != 1)):
            raise ValueError("blocked and contact3 labels must be binary or missing")
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be a positive finite fixed L2 penalty")
    budgets = tuple(budgets)
    if (not budgets or any(not isinstance(n, (int, np.integer)) or isinstance(n, bool) for n in budgets)
            or min(budgets) <= 0 or list(budgets) != sorted(set(budgets))):
        raise ValueError("budgets must be strictly increasing positive integers")
    visibility = _panel_tags(test_visible, len(vx), binary=True)
    difficulty = _panel_tags(test_difficulty, len(vx))
    obstructed = _panel_tags(test_fully_obstructed, len(vx), binary=True)
    vx = vx.astype(np.float64, copy=False)
    order = nested_probe_order(tl, seed)
    rows = []
    for n in map(int, budgets):
        if n > len(order):
            break
        draw = order[:n]
        x, test = _design(tx[draw].astype(np.float64), vx)
        row = {"budget": n, "indices": draw.tolist(), "train_layouts": len(set(tl[draw]))}
        for col, name in enumerate(LABELS):
            train_mask, test_mask = np.isfinite(ty[draw, col]), np.isfinite(vy[:, col])
            target, truth = ty[draw[train_mask], col], vy[test_mask, col]
            if name in ("blocked", "contact3"):
                prevalence, logits = None, None
                if len(target):
                    # Clip only the prior's finite-sample extremes, not test scores.
                    rate = _layout_mean(target, _groups(tl[draw[train_mask]]))
                    prevalence = float(np.clip(rate, .5 / (len(target) + 1.),
                                               1. - .5 / (len(target) + 1.)))
                    logits = _logistic(x[train_mask], target, test[test_mask], regularization, prevalence)
                    if not np.isfinite(logits).all():
                        raise ValueError(f"nonfinite {name} logits at budget {n}")
                row[name], records = _binary(truth, logits, prevalence, vl[test_mask])
                row[name]["train_positives"] = int(target.sum())
                if name == "blocked":
                    row["blocked_by_layout"] = records
                    strata = {}
                    if difficulty is not None:
                        strata["easy"] = difficulty == 0
                        if obstructed is None:
                            strata["fully_obstructed"] = difficulty == 1  # Category A certifies this reset stratum.
                    if obstructed is not None:
                        strata["fully_obstructed"] = obstructed == 1
                    if strata:
                        row[name]["strata"] = {
                            key: _binary(truth[mask], None if logits is None else logits[mask],
                                         prevalence, vl[test_mask][mask])[0]
                            for key, indices in strata.items() for mask in (indices[test_mask],)}
            else:
                angle = name in ("bearing", "recent_heading")
                metric, errors = ("mae_deg" if angle else "mae_m"), None
                if len(target):
                    response = np.column_stack((np.cos(target), np.sin(target))) if angle else target
                    pred = _ridge(x[train_mask], response, test[test_mask], regularization)
                    if angle:
                        delta = np.arctan2(pred[:, 1], pred[:, 0]) - truth
                        errors = np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))
                    else:
                        errors = np.abs(pred - truth)
                    if not np.isfinite(errors).all():
                        raise ValueError(f"nonfinite {name} errors at budget {n}")
                row[name] = _regression(errors, vl[test_mask], metric)
                if visibility is not None and name in ("bearing", "distance"):
                    row[name]["visibility"] = {
                        key: _regression(None if errors is None else errors[mask], vl[test_mask][mask], metric)
                        for key, mask in (("visible", visibility[test_mask] == 1),
                                          ("occluded", visibility[test_mask] == 0),
                                          ("unknown", np.isnan(visibility[test_mask])))}
            row[name].update(train_n=len(target), train_missing=n - len(target), test_missing=len(vx) - len(truth))
        rows.append(row)
    # Identify the same held-out labels and ordering without storing private features.
    panel = hashlib.sha256()
    for key, y in zip(vl, vy[:, 0], strict=True):
        panel.update(repr((key, None if np.isnan(y) else int(y))).encode())
    loss = [row["blocked"]["log_loss"] for row in rows]
    return {"schema_version": 1, "seed": int(seed), "regularization": float(regularization),
            "blocked_panel": panel.hexdigest(), "rows": rows,
            "unavailable_budgets": [int(n) for n in budgets if n > len(order)],
            "mean_blocked_log_loss": float(np.mean(loss)) if len(rows) == len(budgets) and None not in loss else None}


def first_sustained_crossing(budgets, losses, reference):
    """First measured budget at or below reference through the last budget."""
    crossing = None
    if reference is not None and math.isfinite(reference):
        for budget, loss in zip(budgets, losses, strict=True):
            if loss is None or not math.isfinite(loss) or loss > reference:
                crossing = None
            elif crossing is None:
                crossing = int(budget)
    return crossing


def _estimate(values, resamples):
    if not len(values):
        return {"mean": None, "ci95": None, "layouts": 0}
    ci = np.quantile(values[resamples].mean(axis=1), (.025, .975)).tolist() if len(values) > 1 else None
    return {"mean": float(values.mean()), "ci95": ci, "layouts": len(values)}


def compare_probe_curves(candidate, reference, *, reference_budget=1024, seed=0, n_bootstrap=2000):
    """Candidate minus reference, paired by test layout, conditional on fits."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    a, b = candidate["rows"], reference["rows"]
    if (candidate["blocked_panel"] != reference["blocked_panel"]
            or candidate["unavailable_budgets"] != reference["unavailable_budgets"]
            or [(r["budget"], r["indices"]) for r in a] != [(r["budget"], r["indices"]) for r in b]):
        raise ValueError("probe comparison requires the same nested draws and blocked test panel")
    budgets = [r["budget"] for r in b]
    keys = sorted(b[0]["blocked_by_layout"]) if b else []
    rng = np.random.default_rng(seed)
    resamples = rng.integers(len(keys), size=(n_bootstrap, len(keys))) if keys else None
    differences = []
    for ca, rb in zip(a, b, strict=True):
        values = [(ca["blocked_by_layout"][k]["log_loss"], rb["blocked_by_layout"][k]["log_loss"])
                  for k in keys]
        differences.append(np.asarray([x - y for x, y in values]) if all(None not in pair for pair in values)
                           else np.asarray([]))
    complete = bool(keys and all(len(d) for d in differences) and not candidate["unavailable_budgets"])
    ref = next((r["blocked"] for r in b if r["budget"] == reference_budget), {})
    loss, prior = ref.get("log_loss"), ref.get("prevalence_log_loss")
    informative = loss is not None and prior is not None and loss < prior
    crossing = {"reference_budget": reference_budget, "reference_log_loss": loss}
    for name, rows in (("candidate", a), ("reference", b)):
        n = first_sustained_crossing(budgets, [r["blocked"]["log_loss"] for r in rows], loss) if informative else None
        crossing[name] = {"budget": n, "status": ("reached" if n is not None else "not reached") if informative
                          else "uninformative reference"}
    return {"by_budget": {n: _estimate(d, resamples) for n, d in zip(budgets, differences, strict=True)},
            "mean_blocked_log_loss_difference": _estimate(np.mean(differences, axis=0) if complete else np.asarray([]),
                                                          resamples),
            "crossing": crossing, "bootstrap_seed": int(seed), "bootstrap_draws": int(n_bootstrap)}


class _BranchBackend(_CameraBackend):
    """Recovery-capable prelude; stop fork executions on new unsafe contact."""

    fork_start = None

    def _contact_code(self, target, unsafe):
        return self._first_unsafe_kind() if unsafe else int(target)

    def begin_fork(self):
        target, unsafe = self._physics_contacts()
        self.fork_start = self.episode_time_s
        self.fork_initial_unsafe = self._contact_code(False, unsafe)
        self.fork_first = self._contact_code(target, unsafe)
        self.fork_first_s = 0. if self.fork_first else -1.
        self.fork_first_unsafe_s = 0. if unsafe else -1.

    def _contact_types(self):
        contacts = super()._contact_types()
        if self.fork_start is None or not self._tracking_contacts:
            return contacts
        target, unsafe = self._sampled_contacts
        time = self.episode_time_s - self.fork_start
        code = self._contact_code(target, unsafe)
        if code and not self.fork_first:
            self.fork_first, self.fork_first_s = code, time
        if unsafe and self.fork_first_unsafe_s < 0.:
            self.fork_first_unsafe_s = time
        if not unsafe:
            self.fork_initial_unsafe = 0
        # Starting in contact must permit a real reverse; recontact after
        # separating (or contact with a different obstacle type) ends the fork.
        return target and not unsafe, unsafe and code != self.fork_initial_unsafe


def _action_vector(control):
    return np.asarray((control.pan_rad, control.tilt_rad, control.steering_rad, control.drive_mps), np.float32)


def _rgb(observation):
    return np.frombuffer(observation.rgb, dtype=np.uint8).reshape(observation.height, observation.width, 3)


def _geometry(backend, diagnostic):
    (bearing, distance, clearance, blocked, yaw), (x, y) = _labels(backend)
    layout = diagnostic["layout"]
    support = VEHICLE_HALF_LENGTH * abs(math.cos(yaw)) + OUTER_HALF_WIDTH_M * abs(math.sin(yaw))
    passed = x - support > layout["obstacle"][0] + BARRIER_HALF_LENGTH
    return np.asarray((x, y, yaw, bearing, distance, clearance, blocked, passed), dtype=np.float64)


def _state(backend, diagnostic):
    p, cid, vehicle = backend._p, backend.client_id, backend.vehicle_id
    return (diagnostic["position_m"], diagnostic["orientation_xyzw"], diagnostic["physics_ticks"],
            p.getBaseVelocity(vehicle, physicsClientId=cid),
            tuple(p.getJointStates(vehicle, list(range(p.getNumJoints(vehicle, physicsClientId=cid))),
                                   physicsClientId=cid)))


def _prelude(backend, seed, maneuver_seed, exposure):
    rng = np.random.default_rng(maneuver_seed)
    scenario = int(maneuver_seed % len(BRANCH_SCENARIOS))
    observation = backend.reset(seed=seed, exposure_intervals=exposure)
    history, actions, visibility, geometry = [observation], [], [backend.ball_visible], []
    calibration = backend.config.calibration
    for step in range((2, 12, 20)[scenario]):
        diagnostic = backend.diagnostics()
        geometry.append(_geometry(backend, diagnostic))
        layout = diagnostic["layout"]
        ox, oy = layout["obstacle"]
        x, y, _ = diagnostic["position_m"]
        yaw = backend._p.getEulerFromQuaternion(diagnostic["orientation_xyzw"])[2]
        if scenario == 0:
            steer = rng.uniform(-.15, .15) * calibration.steering_limit_rad
        else:
            gap = oy - math.copysign(.54, oy)
            if scenario == 1:
                waypoint = (ox, oy)
            elif x < ox - .55:
                waypoint = (ox - .32, gap)
            elif x < ox + .38:
                waypoint = (ox + .65, gap)
            else:
                waypoint = layout["target"]
            error = math.atan2(waypoint[1] - y, waypoint[0] - x) - yaw
            error = math.atan2(math.sin(error), math.cos(error))
            steer = float(np.clip(-.75 * error, -calibration.steering_limit_rad, calibration.steering_limit_rad))
        control = Control(0., calibration.tilt_neutral_rad, steer, calibration.forward_limit_mps)
        snapshot = backend.snapshot() if step >= 2 else None
        result = backend.step(control, training=False)
        if result.end_reason:
            if snapshot is None:
                raise RuntimeError("branch prelude ended before three observations")
            backend.restore(snapshot)
            break
        if not result.receipt.accepted or not math.isclose(result.observation.capture_time_s - observation.capture_time_s,
                                                           backend.config.control_interval_s, abs_tol=1e-9):
            raise RuntimeError("branch prelude has an incomplete control interval")
        observation = result.observation
        history.append(observation)
        visibility.append(backend.ball_visible)
        actions.append(_action_vector(result.receipt.executed_controls))
        if step >= 1:
            current = backend.diagnostics()
            if (scenario == 1 and current["unsafe_contact"]) or (scenario == 2 and current["passed_barrier"]):
                break
    if len(geometry) < len(history):
        geometry.append(_geometry(backend, backend.diagnostics()))
    return history[-3:], np.stack(actions[-2:]), np.stack(geometry[-3:]), visibility[-3:], scenario


def branch_case(seed, difficulty, maneuver_seed, *, size=(160, 120), topdown=False):
    """Capture a Plan 23 branch panel; all values are numeric, without object arrays.

    Timestamps are episode seconds; horizon offsets and first-contact times are
    relative to the fork. Invalid observed slots use zero pixels and timestamp
    -1. An early real terminal observation is stored separately, never padded.
    """
    config, exposure = _sim_config(difficulty, size)
    config = replace(config, deadline_s=30.)  # Leave five nominal seconds after the longest prelude.
    interval = config.control_interval_s
    stops = np.rint(np.asarray(BRANCH_HORIZONS) / interval).astype(int) - 1
    branches, steps = len(BRANCH_NAMES), int(stops[-1] + 1)
    case = {"schema_version": 1, "layout_seed": int(seed), "maneuver_seed": int(maneuver_seed),
            "difficulty": float(difficulty), "horizon_s": np.asarray(BRANCH_HORIZONS), "horizon_index": stops,
            "planned_dt": np.full((branches, steps), interval, np.float32),
            "future_rgb": np.zeros((branches, steps, size[1], size[0], 3), np.uint8),
            "future_t_s": np.full((branches, steps), -1.), "future_valid": np.zeros((branches, steps), bool),
            "future_geometry": np.zeros((branches, steps, len(BRANCH_GEOMETRY))),
            "future_contact": np.zeros((branches, steps), np.int8), "future_visible": np.zeros((branches, steps), bool),
            "terminal_rgb": np.zeros((branches, size[1], size[0], 3), np.uint8),
            "terminal_geometry": np.zeros((branches, len(BRANCH_GEOMETRY))),
            "terminal_t_s": np.full(branches, -1.), "end_reason": np.zeros(branches, np.int8),
            "first_contact_code": np.zeros(branches, np.int8), "first_contact_s": np.full(branches, -1.),
            "first_unsafe_s": np.full(branches, -1.)}
    if topdown:
        case["future_topdown_rgb"] = np.zeros_like(case["future_rgb"])
        case["terminal_topdown_rgb"] = np.zeros_like(case["terminal_rgb"])
    with _BranchBackend(config, run_id="plan23-branch", practice=True) as backend:
        history, actions, history_geometry, visible, scenario = _prelude(backend, int(seed), int(maneuver_seed), exposure)
        snapshot = backend.snapshot()
        diagnostic = backend.diagnostics()
        geometry = _geometry(backend, diagnostic)
        state = _state(backend, diagnostic)
        layout = diagnostic["layout"]
        contact = backend._contact_code(diagnostic["target_contact"], diagnostic["unsafe_contact"])
        case.update(history_rgb=np.stack([_rgb(obs) for obs in history]), history_action=actions,
                    history_t_s=np.asarray([obs.capture_time_s for obs in history]),
                    history_dt=np.diff([obs.capture_time_s for obs in history]).astype(np.float32),
                    history_geometry=history_geometry, history_visible=np.asarray(visible, dtype=bool),
                    start_geometry=geometry, start_contact=contact,
                    target_xy=np.asarray(layout["target"]), barrier_xy=np.asarray(layout["obstacle"]),
                    requested_scenario=scenario, scenario=1 if diagnostic["unsafe_contact"] else 2 if geometry[-1] else 0,
                    fully_obstructed=bool(layout["curriculum"]["all_straight_approaches_blocked"]))
        if topdown:
            case["start_topdown_rgb"] = backend.render_topdown()
        cal = config.calibration
        turn = .75 * cal.steering_limit_rad
        camera = history[-1].executed_controls
        controls = [Control(camera.pan_rad, camera.tilt_rad, steering, speed) for steering, speed in
                    ((0., cal.forward_limit_mps), (-turn, cal.forward_limit_mps), (turn, cal.forward_limit_mps),
                     (0., -cal.reverse_limit_mps))]
        case["planned_action"] = np.repeat(np.stack([_action_vector(c) for c in controls])[:, None], steps, axis=1)
        ticks = round(interval / config.physics_dt_s)
        for branch, control in enumerate(controls):
            backend.fork_start = None
            backend.restore(snapshot)
            if _state(backend, backend.diagnostics()) != state or not np.array_equal(backend.render(), _rgb(history[-1])):
                raise RuntimeError("branch restoration changed the observed starting state")
            backend.begin_fork()
            for k in range(steps):
                result = backend.step(control, training=False)
                obs = result.observation
                diagnostic = backend.diagnostics()
                if not result.receipt.accepted or result.receipt.executed_controls != control:
                    raise RuntimeError("branch action was not executed as specified")
                if diagnostic["fallback_ticks"]:
                    raise RuntimeError("branch action expired before capture")
                g = _geometry(backend, diagnostic)
                visible_now = backend.ball_visible
                top = backend.render_topdown() if topdown else None
                if diagnostic["physics_ticks"] == state[2] + (k + 1) * ticks:
                    case["future_rgb"][branch, k] = _rgb(obs)
                    case["future_t_s"][branch, k] = obs.capture_time_s
                    case["future_valid"][branch, k] = True
                    case["future_geometry"][branch, k] = g
                    case["future_visible"][branch, k] = visible_now
                    case["future_contact"][branch, k] = backend._contact_code(diagnostic["target_contact"],
                                                                              diagnostic["unsafe_contact"])
                    if topdown:
                        case["future_topdown_rgb"][branch, k] = top
                if result.end_reason:
                    case["end_reason"][branch] = BRANCH_END_REASONS.index(result.end_reason)
                    case["terminal_rgb"][branch] = _rgb(obs)
                    case["terminal_geometry"][branch] = g
                    case["terminal_t_s"][branch] = obs.capture_time_s
                    if topdown:
                        case["terminal_topdown_rgb"][branch] = top
                    break
            case["first_contact_code"][branch] = backend.fork_first
            case["first_contact_s"][branch] = backend.fork_first_s
            case["first_unsafe_s"][branch] = backend.fork_first_unsafe_s
    case["horizon_valid"] = case["future_valid"][:, stops]
    observed = case["first_contact_s"][:, None]
    case["first_contact_by_horizon"] = np.where((observed >= 0.) & (observed <= case["horizon_s"] + 1e-9),
                                               case["first_contact_code"][:, None], 0).astype(np.int8)
    unsafe = case["first_unsafe_s"][0]
    case["contact3"] = int(0. <= unsafe <= 3. + 1e-9)
    case["contact3_valid"] = bool(not case["start_contact"] and (case["contact3"] or case["horizon_valid"][0, 1]))
    return case


def _assignment(predictions, observed, left, right):
    a, b = predictions[left], predictions[right]
    u, v = observed[left], observed[right]
    # Correct-versus-swapped squared costs differ by 2(a-b)·(u-v).
    margin = float((a - b) @ (u - v))
    if not math.isfinite(margin):
        raise ValueError("nonfinite branch assignment margin")
    return .5 if margin == 0. else float(margin > 0.)


def _branch_rollout(model, case, device):
    import torch

    actions = np.asarray(case["planned_action"])
    dt = np.asarray(case["planned_dt"])
    if not np.all(dt == dt[:1]) or np.any(dt <= 0):
        raise ValueError("competing branches must share the full nominal clock")
    history = model.encode(torch.as_tensor(case["history_rgb"], dtype=torch.uint8, device=device))
    z = history.unsqueeze(0).expand(len(BRANCH_NAMES), -1, -1)
    a = torch.as_tensor(case["history_action"], device=device).unsqueeze(0).expand(len(z), -1, -1)
    d = torch.as_tensor(case["history_dt"], device=device).unsqueeze(0).expand(len(z), -1)
    predicted = []
    for u, step_dt in zip(actions.swapaxes(0, 1), dt.T, strict=True):
        a = torch.cat((a, torch.as_tensor(u, device=device)[:, None]), dim=1)
        d = torch.cat((d, torch.as_tensor(step_dt, device=device)[:, None]), dim=1)
        next_z = model.predict(z, a, d)
        predicted.append(next_z)
        z = torch.cat((z[:, 1:], next_z[:, None]), dim=1)
        a, d = a[:, 1:], d[:, 1:]
    at = np.asarray(case["horizon_index"], dtype=int)
    prediction = torch.stack(predicted, dim=1).double().cpu().numpy()[:, at]
    valid = np.asarray(case["horizon_valid"], dtype=bool)
    if not np.array_equal(valid, np.asarray(case["future_valid"])[:, at]):
        raise ValueError("horizon validity disagrees with observation validity")
    actual = np.zeros_like(prediction)
    if valid.any():
        images = np.asarray(case["future_rgb"])[:, at][valid]
        actual[valid] = model.encode(torch.as_tensor(images, dtype=torch.uint8, device=device)).double().cpu().numpy()
    if not np.isfinite(prediction).all() or not np.isfinite(actual).all():
        raise ValueError("branch encoder or predictor emitted nonfinite features")
    return prediction, actual, valid


_BRANCH_PAIRS = tuple(combinations(range(len(BRANCH_NAMES)), 2))


def _score_case(case, prediction, observed, valid, seed):
    shape = len(BRANCH_HORIZONS), len(_BRANCH_PAIRS)
    correct, permuted, no_motion = (np.full(shape, -1.) for _ in range(3))
    gap, yaw_gap = (np.full(shape, -1.) for _ in range(2))
    permutation = np.random.default_rng(np.random.SeedSequence([
        seed, int(case["layout_seed"]), int(case["maneuver_seed"]), 0x4252414E,
    ])).permutation(len(BRANCH_NAMES))
    at = np.asarray(case["horizon_index"], dtype=int)
    pose = np.asarray(case["future_geometry"])[:, at, :3]
    for h in range(len(BRANCH_HORIZONS)):
        p, y = prediction[:, h], observed[:, h]
        for k, (a, b) in enumerate(_BRANCH_PAIRS):
            if valid[a, h] and valid[b, h]:
                correct[h, k] = _assignment(p, y, a, b)
                permuted[h, k] = _assignment(p[permutation], y, a, b)
                no_motion[h, k] = .5  # Repeating the last shared embedding implies exact ties.
                gap[h, k] = np.linalg.norm(pose[a, h, :2] - pose[b, h, :2])
                delta = pose[a, h, 2] - pose[b, h, 2]
                yaw_gap[h, k] = math.degrees(abs(math.atan2(math.sin(delta), math.cos(delta))))
    ends = np.asarray(case["end_reason"])
    reasons = np.where(valid, 0, ends[:, None])
    return {"layout_seed": int(case["layout_seed"]), "maneuver_seed": int(case["maneuver_seed"]),
            "scenario": int(case["scenario"]), "permutation": permutation.tolist(),
            "pair_valid": (correct >= 0.).tolist(), "match": correct.tolist(), "permuted_match": permuted.tolist(),
            "no_motion_match": no_motion.tolist(), "position_gap_m": gap.tolist(), "yaw_gap_deg": yaw_gap.tolist(),
            "horizon_valid": valid.tolist(), "early_end": reasons.tolist(),
            "first_contact_by_horizon": np.asarray(case["first_contact_by_horizon"]).tolist()}


def _branch_summary(records, *, seed, n_bootstrap):
    horizons = {}
    for h, seconds in enumerate(BRANCH_HORIZONS):
        layouts, contacts, early_ends = {}, {}, {}
        total_contacts = np.zeros(len(CONTACT_KINDS), dtype=int)
        total_ends = np.zeros(len(BRANCH_END_REASONS), dtype=int)
        for record in records:
            key = record["layout_seed"]
            valid = np.asarray(record["pair_valid"][h], dtype=bool)
            scores = np.asarray([record[name][h] for name in ("match", "permuted_match", "no_motion_match",
                                                              "position_gap_m", "yaw_gap_deg")]).T
            layouts.setdefault(key, []).extend(scores[valid].tolist())
            count = np.bincount(np.asarray(record["first_contact_by_horizon"])[:, h], minlength=len(CONTACT_KINDS))
            ends = np.bincount(np.asarray(record["early_end"])[:, h], minlength=len(BRANCH_END_REASONS))
            contacts.setdefault(key, []).append(count / len(BRANCH_NAMES))
            early_ends.setdefault(key, []).append(ends / len(BRANCH_NAMES))
            total_contacts += count
            total_ends += ends
        all_pairs = [np.asarray(v) for v in layouts.values() if v]
        by_layout = np.asarray([v.mean(axis=0) for v in all_pairs]).reshape(-1, 5)
        distinct = [v[(v[:, 3] >= .05) | (v[:, 4] >= 5.)] for v in all_pairs]
        distinct = [v for v in distinct if len(v)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, seconds]))
        resamples = rng.integers(len(all_pairs), size=(n_bootstrap, len(all_pairs))) if all_pairs else None

        def fractions(groups, width):
            return np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0).tolist() if groups else [None] * width

        horizons[seconds] = {
            "eligible_pairs": sum(map(len, all_pairs)), "total_pairs": len(records) * len(_BRANCH_PAIRS),
            "eligible_layouts": len(all_pairs), "total_layouts": len(layouts),
            "match": _estimate(by_layout[:, 0], resamples), "permuted_match": _estimate(by_layout[:, 1], resamples),
            "no_motion_match": _estimate(by_layout[:, 2], resamples),
            "match_minus_permuted": _estimate(by_layout[:, 0] - by_layout[:, 1], resamples),
            "position_gap_m": _estimate(by_layout[:, 3], resamples), "yaw_gap_deg": _estimate(by_layout[:, 4], resamples),
            "physically_distinct_pairs": sum(map(len, distinct)),
            "match_on_physically_distinct_pairs": float(np.mean([v[:, 0].mean() for v in distinct])) if distinct else None,
            "first_contact_counts": dict(zip(CONTACT_KINDS, total_contacts.tolist(), strict=True)),
            "first_contact_fractions": dict(zip(CONTACT_KINDS, fractions(contacts, len(CONTACT_KINDS)), strict=True)),
            "early_end_counts": dict(zip(BRANCH_END_REASONS[1:], total_ends[1:].tolist(), strict=True)),
            "early_end_fractions": dict(zip(BRANCH_END_REASONS[1:], fractions(early_ends, len(BRANCH_END_REASONS))[1:],
                                            strict=True)),
        }
    return horizons


def score_branches(model, cases, device, *, seed=0, n_bootstrap=2000):
    """Roll out from the common RGB history only, then encode valid targets.

    Per-case pair arrays use horizon-major order and -1 for invalid slots.
    Uniform independent command permutations include identity by design.
    A physically distinct observed pair differs by >=5 cm or >=5 degrees.
    """
    import torch

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    training = getattr(model, "training", None)
    if training is not None:
        model.eval()
    try:
        with torch.inference_mode():
            records = [_score_case(case, *_branch_rollout(model, case, device), seed) for case in cases]
    finally:
        if training is not None:
            model.train(training)
    return {"schema_version": 1, "branch_names": list(BRANCH_NAMES), "pair_indices": [list(p) for p in _BRANCH_PAIRS],
            "horizons": _branch_summary(records, seed=seed, n_bootstrap=n_bootstrap), "cases": records,
            "bootstrap_seed": int(seed), "bootstrap_draws": int(n_bootstrap)}


def compare_branch_scores(candidate, reference, *, seed=0, n_bootstrap=2000):
    """Paired assignment-rate difference on exactly the same observable pairs."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    def panel(result):
        rows = result["cases"]
        by_id = {(r["layout_seed"], r["maneuver_seed"]): r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError("duplicate branch case identity")
        return by_id

    a, b = panel(candidate), panel(reference)
    if a.keys() != b.keys() or candidate["pair_indices"] != reference["pair_indices"]:
        raise ValueError("branch comparison requires identical cases and pair ordering")
    for key in a:
        if not np.array_equal(a[key]["pair_valid"], b[key]["pair_valid"]):
            raise ValueError("branch comparison requires identical horizon validity")
    estimates = {}
    for h, seconds in enumerate(BRANCH_HORIZONS):
        groups = {}
        for key in sorted(a):
            left, right = a[key], b[key]
            mask = np.asarray(left["pair_valid"][h], dtype=bool)
            delta = np.asarray(left["match"][h])[mask] - np.asarray(right["match"][h])[mask]
            groups.setdefault(key[0], []).extend(delta.tolist())
        values = np.asarray([np.mean(group) for group in groups.values() if group])
        rng = np.random.default_rng(np.random.SeedSequence([seed, seconds]))
        resamples = rng.integers(len(values), size=(n_bootstrap, len(values))) if len(values) else None
        estimates[seconds] = {**_estimate(values, resamples), "eligible_pairs": sum(map(len, groups.values()))}
    return {"horizons": estimates, "bootstrap_seed": int(seed), "bootstrap_draws": int(n_bootstrap)}
