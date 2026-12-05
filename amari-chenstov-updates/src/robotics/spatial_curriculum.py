"""Fix 9 reset-only quantile transport. All returned geometry is privileged.

The target law is admitted once against the *whole* barrier path, never against
the current difficulty. Initial barriers are uniform on a connected feasible
interval; final barriers remain uniform on a positive-width blocking interval.
No policies, rewards, Bullet clients, files, or model inference are used here.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Iterable

from .curriculum import (
    BARRIER_HALF_LENGTH, BARRIER_HALF_WIDTH, BARRIER_X, CLEARANCE_M,
    MAX_LAYOUT_ATTEMPTS, VEHICLE_HALF_LENGTH, WALL_Y, direct_path_blocked,
)
from .drift import smoothstep5, steering_gain

if TYPE_CHECKING:
    from .simulator import SimulatorConfig

LAYOUT_VERSION = "spatial-curriculum-v1"
TARGET_RADIUS_M = .10
CHASSIS_HALF_WIDTH_M = .067
# Encloses wheels even at arbitrary steering: .078 + hypot(.035, .012).
OUTER_HALF_WIDTH_M = .078 + math.hypot(.035, .012)
OUTER_RADIUS_M = math.hypot(VEHICLE_HALF_LENGTH, OUTER_HALF_WIDTH_M)
BEARING_LIMIT_RAD = math.radians(25)
BLOCKING_MARGIN_M = .025
BLOCKING_INSET_M = .005
MIN_BLOCKING_WIDTH_M = .08
BASE_STREAM = 0x53504154
BARRIER_STREAM = 0x42415252


def difficulty(exposure: float, total: int = 1024) -> float:
    """Observation-clock H((n / total - .125) / .75), held outside the ramp."""
    if (isinstance(exposure, bool) or not math.isfinite(exposure) or exposure < 0
            or type(total) is not int or total <= 0):
        raise ValueError("expected nonnegative finite exposure and positive integer total")
    return smoothstep5((exposure / total - .125) / .75)


def target_bearing(layout: dict[str, Any]) -> float:
    sx, sy = layout["start"]
    tx, ty = layout["target"]
    angle = math.atan2(ty - sy, tx - sx) - layout["yaw"]
    return math.atan2(math.sin(angle), math.cos(angle))


def target_visible(layout: dict[str, Any], config: SimulatorConfig) -> bool:
    """Whole ball inside the neutral camera frustum (occlusion is separate).

    Camera offset/height and target height match simulator.render/_build_world.
    The nominal reset height .045 is conservative for the settled camera.
    """
    sx, sy = layout["start"]
    tx, ty = layout["target"]
    yaw, tilt = layout["yaw"], config.calibration.tilt_neutral_rad
    forward = (tx - sx) * math.cos(yaw) + (ty - sy) * math.sin(yaw) - .06
    lateral = -(tx - sx) * math.sin(yaw) + (ty - sy) * math.cos(yaw)
    vertical = .10 - (.045 + .18)
    depth = forward * math.cos(tilt) + vertical * math.sin(tilt)
    up = -forward * math.sin(tilt) + vertical * math.cos(tilt)
    horizontal = math.tan(math.radians(config.horizontal_fov_deg) / 2)
    vertical_fov = horizontal * config.height / config.width
    return (depth > TARGET_RADIUS_M
            and depth * horizontal - abs(lateral) > TARGET_RADIUS_M * math.hypot(1., horizontal)
            and depth * vertical_fov - abs(up) > TARGET_RADIUS_M * math.hypot(1., vertical_fov))


def approach_envelope(layout: dict[str, Any]) -> tuple[float, float]:
    """Lateral center crossings at barrier x for *all* possible straight hits.

    Any chassis/wheel contact with the ball puts the vehicle center within
    R_outer + R_ball of its center. Thus all contact-capable headings lie in
    the tangent cone to that disk, including headings that only graze the ball.
    Enclosing the vehicle here broadens the cone; it does NOT inflate barriers.
    """
    sx, sy = layout["start"]
    tx, ty = layout["target"]
    ox, _ = layout["obstacle"]
    distance = math.hypot(tx - sx, ty - sy)
    reach = OUTER_RADIUS_M + TARGET_RADIUS_M
    if not sx < ox < tx - reach or distance <= reach:
        raise ValueError("barrier must precede every possible target contact")
    angle = math.atan2(ty - sy, tx - sx)
    spread = math.asin(reach / distance)
    if abs(angle) + spread >= math.pi / 2:
        raise ValueError("contact cone must face forward")
    return (sy + (ox - sx) * math.tan(angle - spread),
            sy + (ox - sx) * math.tan(angle + spread))


def straight_contact_margin(layout: dict[str, Any]) -> float:
    """Certified minimum physical overlap for every straight contact approach.

    At barrier x, the chassis contains a disk of radius .067, at every heading.
    Its distance from the actual, UNINFLATED barrier is bounded by the two cone
    endpoints. A positive result guarantees physical penetration before ball
    contact, not just intersection with a clearance-expanded swept centerline.
    Negative means uncertified, not necessarily navigable.
    """
    low, high = approach_envelope(layout)
    oy = layout["obstacle"][1]
    separation = max(0., max(abs(low - oy), abs(high - oy)) - BARRIER_HALF_WIDTH)
    return CHASSIS_HALF_WIDTH_M - separation


def all_straight_approaches_blocked(layout: dict[str, Any], *, margin_m: float = BLOCKING_MARGIN_M) -> bool:
    if not math.isfinite(margin_m) or margin_m <= 0:
        raise ValueError("physical overlap margin must be positive and finite")
    return straight_contact_margin(layout) >= margin_m - 1e-12


def _route_requirements(config: SimulatorConfig) -> tuple[float, float]:
    radii = []
    for alpha in (0., 1.):
        angle = config.calibration.steering_limit_rad * steering_gain(alpha)
        if not 0 < angle < math.pi / 2:
            raise ValueError("unsupported effective steering limit")
        radii.append(.20 / math.tan(angle))
    return max(radii), OUTER_HALF_WIDTH_M + CLEARANCE_M


def feasible_routes(layout: dict[str, Any], config: SimulatorConfig) -> tuple[str, ...]:
    """Wall/turn-radius admission screen at both gains, not a control proof."""
    sx, sy = layout["start"]
    tx, ty = layout["target"]
    ox, oy = layout["obstacle"]
    footprint = OUTER_RADIUS_M + CLEARANCE_M
    radius, width = _route_requirements(config)
    if not (footprint < sx < ox - BARRIER_HALF_LENGTH < ox + BARRIER_HALF_LENGTH < tx < 3.6 - footprint
            and max(abs(sy), abs(ty)) < WALL_Y - footprint
            and abs(oy) + BARRIER_HALF_WIDTH <= WALL_Y
            and min(ox - BARRIER_HALF_LENGTH - sx, tx - ox - BARRIER_HALF_LENGTH) > radius + width
            and target_visible(layout, config)):
        return ()
    return tuple(side for side, passage in (
        ("left", WALL_Y - oy - BARRIER_HALF_WIDTH),
        ("right", WALL_Y + oy - BARRIER_HALF_WIDTH),
    ) if passage > radius + width)


def barrier_intervals(layout: dict[str, Any], config: SimulatorConfig) -> tuple[tuple, tuple]:
    """Connected feasible I and positive-width, physically blocking J subset I.

    The left/right passage sets overlap for the declared calibration, so their
    union covers I, although a given barrier need not allow both passages.
    Rejecting an unsupported configuration happens before difficulty is used.
    """
    radius, width = _route_requirements(config)
    if radius + width >= WALL_Y - BARRIER_HALF_WIDTH:
        raise ValueError("no connected broad interval with overlapping route sets")
    low, high = config.barrier_bounds
    footprint = OUTER_RADIUS_M + CLEARANCE_M
    if max(abs(layout["start"][1]), abs(layout["target"][1])) >= WALL_Y - footprint:
        raise ValueError("endpoint_wall_clearance")
    if not target_visible(layout, config):
        raise ValueError("target_outside_camera_frustum")
    for y in (low, high):
        candidate = {**layout, "obstacle": (BARRIER_X, y)}
        if not feasible_routes(candidate, config):
            raise ValueError("endpoint_or_route_clearance")
    edge_low, edge_high = approach_envelope(layout)
    reach = BARRIER_HALF_WIDTH + CHASSIS_HALF_WIDTH_M - BLOCKING_MARGIN_M - BLOCKING_INSET_M
    blocking = (max(low, edge_high - reach), min(high, edge_low + reach))
    if blocking[1] - blocking[0] < MIN_BLOCKING_WIDTH_M:
        raise ValueError("no_positive_width_blocking_interval")
    return (low, high), blocking


def sample_layout(seed: int, exposure: float, config: SimulatorConfig) -> dict[str, Any]:
    """Pure paired draw. Uniform bearing is proposed relative to chassis yaw.

    Named independent streams isolate barrier quantiles from target admission.
    Mirroring is applied to the entire draw, including quantile transport.
    """
    import numpy as np

    if type(seed) is not int or seed < 0:
        raise ValueError("layout seed must be a nonnegative integer")
    if config.layout_version != LAYOUT_VERSION:
        raise ValueError("sample_layout requires spatial-curriculum-v1")
    actual = exposure if config.curriculum_exposure_override is None else config.curriculum_exposure_override
    difficulty(exposure, config.curriculum_total_intervals)
    d = difficulty(actual, config.curriculum_total_intervals)
    # Fail promptly for an unsupported calibration instead of retrying it 1024 times.
    radius, width = _route_requirements(config)
    if radius + width >= WALL_Y - BARRIER_HALF_WIDTH:
        raise ValueError("calibration has no connected feasible broad barrier interval")
    rng = np.random.default_rng(np.random.SeedSequence([seed, BASE_STREAM]))
    barrier_rng = np.random.default_rng(np.random.SeedSequence([seed, BARRIER_STREAM]))
    mirror = 1 if rng.integers(2) else -1
    base_config = (config if mirror == 1 else replace(
        config, barrier_bounds=(-config.barrier_bounds[1], -config.barrier_bounds[0])))
    u = float(barrier_rng.random())
    reasons: dict[str, int] = {}
    for attempt in range(MAX_LAYOUT_ATTEMPTS):
        sx, sy = float(rng.uniform(.4, .6)), float(rng.uniform(-.15, .15))
        yaw = float(rng.uniform(-math.radians(10), math.radians(10)))
        bearing = float(rng.uniform(-BEARING_LIMIT_RAD, BEARING_LIMIT_RAD))
        target = (2.9, sy + (2.9 - sx) * math.tan(yaw + bearing))
        base = {"start": (sx, sy), "yaw": yaw, "target": target, "obstacle": (BARRIER_X, 0.)}
        try:
            initial, final = barrier_intervals(base, base_config)
        except ValueError as exc:
            reason = str(exc)
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        q0 = initial[0] + u * (initial[1] - initial[0])
        q1 = final[0] + u * (final[1] - final[0])
        y = (1. - d) * q0 + d * q1
        layout = {"start": (sx, mirror * sy), "yaw": mirror * yaw,
                  "target": (target[0], mirror * target[1]),
                  "obstacle": (BARRIER_X, mirror * y), "mirror": mirror}
        # Reflect bounds as well; no difficulty-specific rejection takes place.
        reflect = lambda interval: list(interval) if mirror == 1 else [-interval[1], -interval[0]]
        layout["curriculum"] = {
            "layout_version": LAYOUT_VERSION, "difficulty": d,
            "reset_exposure_intervals": float(exposure), "curriculum_exposure_intervals": float(actual),
            "target_bearing_rad": target_bearing(layout), "target_visible": target_visible(layout, config),
            "initial_interval_m": reflect(initial), "blocking_interval_m": reflect(final),
            "quantile": u if mirror == 1 else 1. - u,
            "initial_quantile_m": mirror * q0, "final_quantile_m": mirror * q1,
            "initial_barrier_law": "uniform_connected_feasible_interval",
            "blocking_margin_m": BLOCKING_MARGIN_M,
            "straight_contact_margin_m": straight_contact_margin(layout),
            "all_straight_approaches_blocked": config.obstacle_enabled and all_straight_approaches_blocked(layout),
            "direct_path_blocked": config.obstacle_enabled and direct_path_blocked(layout, clearance_m=0.),
            "feasible_routes": list(feasible_routes(layout, config)),
            "proposals": attempt + 1, "rejected_proposals": attempt, "rejection_counts": reasons,
            "base_rng_stream": f"SeedSequence([seed, {BASE_STREAM}])",
            "barrier_rng_stream": f"SeedSequence([seed, {BARRIER_STREAM}])",
            "privileged": True,
        }
        return layout
    raise RuntimeError(f"no spatial layout after {MAX_LAYOUT_ATTEMPTS} proposals: {reasons}")


def geometry_audit(config: SimulatorConfig, *, seeds: Iterable[int] = range(1024),
                   exposures: Iterable[float] | None = None) -> dict[str, Any]:
    """Thousands of cheap paired draws; deterministic JSON, no physics or I/O."""
    from statistics import fmean, pvariance

    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("audit seeds must be nonempty and unique")
    exposures = tuple(exposures) if exposures is not None else tuple(
        x * config.curriculum_total_intervals for x in (0., .125, .25, .375, .5, .625, .75, .875, 1.))
    if not exposures:
        raise ValueError("audit exposures must be nonempty")
    rows, paired = [], {}
    paired_constant = True
    for exposure in exposures:
        layouts = [sample_layout(seed, exposure, config) for seed in seeds]
        for seed, layout in zip(seeds, layouts):
            base = tuple(layout[k] for k in ("start", "yaw", "target", "mirror"))
            paired_constant &= paired.setdefault(seed, base) == base
        bearings = [math.degrees(target_bearing(v)) for v in layouts]
        ys = [v["obstacle"][1] for v in layouts]
        rejected = sum(v["curriculum"]["rejected_proposals"] for v in layouts)
        reasons: dict[str, int] = {}
        for v in layouts:
            for name, count in v["curriculum"]["rejection_counts"].items():
                reasons[name] = reasons.get(name, 0) + count
        fraction = lambda predicate: sum(bool(predicate(v)) for v in layouts) / len(layouts)
        ordered = sorted(bearings)
        rows.append({
            "exposure": float(exposure), "difficulty": layouts[0]["curriculum"]["difficulty"],
            "accepted": len(layouts), "rejected": rejected, "rejection_counts": reasons,
            "rejection_rate": rejected / (len(layouts) + rejected),
            "bearing_min_deg": min(bearings), "bearing_max_deg": max(bearings),
            "bearing_quantiles_deg": [ordered[round(q * (len(ordered) - 1))] for q in (0., .1, .25, .5, .75, .9, 1.)],
            "bearing_within_5deg_fraction": sum(abs(b) <= 5 for b in bearings) / len(bearings),
            "bearing_left_fraction": sum(b > 5 for b in bearings) / len(bearings),
            "bearing_right_fraction": sum(b < -5 for b in bearings) / len(bearings),
            "clear_fraction": fraction(lambda v: not v["curriculum"]["direct_path_blocked"]),
            "all_straight_blocked_fraction": fraction(lambda v: v["curriculum"]["all_straight_approaches_blocked"]),
            "visible_fraction": fraction(lambda v: target_visible(v, config)),
            "feasible_fraction": fraction(lambda v: feasible_routes(v, config)),
            "one_side_only_fraction": fraction(lambda v: len(feasible_routes(v, config)) == 1),
            "barrier_mean_m": fmean(ys), "barrier_variance_m2": pvariance(ys),
            "min_physical_overlap_m": min(straight_contact_margin(v) for v in layouts),
            "min_conditional_endpoint_width_m": min(
                v["curriculum"]["blocking_interval_m"][1] - v["curriculum"]["blocking_interval_m"][0] for v in layouts),
        })
    return {"schema_version": 1, "layout_version": LAYOUT_VERSION, "settings": asdict(config),
            "seeds": list(seeds), "rows": rows, "target_law_paired_constant": bool(paired_constant),
            "target_law_digest": hashlib.sha256(json.dumps(list(paired.items()), sort_keys=True).encode()).hexdigest(),
            "bearing_side_threshold_deg": 5., "bearing_proposal_bounds_deg": [-25., 25.],
            "physical_overlap_margin_m": BLOCKING_MARGIN_M,
            "straight_blockage_certificate": "outer contact cone; inscribed physical chassis disk at barrier x",
            "initial_clear_definition": "uninflated swept full vehicle on start-target centerline",
            "scripted_controller_checked": False, "diagnostic_only": True,
            "learning_samples": 0, "navigation_success_claim": False}
