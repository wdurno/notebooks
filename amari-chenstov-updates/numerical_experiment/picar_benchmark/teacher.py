"""Plan 24 development-only geometry, scoring, and privileged demonstrations.

Only RobotObservation and the explicit task instruction cross the policy
boundary. Layouts, planner state, and outcomes are private benchmark data.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import math
import random
from typing import Callable

from src.robotics.actions import Calibration
from src.robotics.curriculum import BARRIER_HALF_LENGTH, BARRIER_HALF_WIDTH, WALL_Y, direct_path_blocked
from src.robotics.geometry import target_geometry
from src.robotics.protocol import Control, RobotObservation
from src.robotics.simulator import PyBulletBackend, SimulatorConfig, vertical_fov_deg
from src.robotics.spatial_curriculum import OUTER_HALF_WIDTH_M, target_visible


CONVENTIONS = {"stop": ("near", "far"), "passage": ("left", "right")}
INSTRUCTIONS = {
    "near": "Stop near the ball without touching it.",
    "far": "Stop farther from the ball without touching it.",
    "left": "Pass the obstacle on the left, then approach the ball.",
    "right": "Pass the obstacle on the right, then approach the ball.",
}
STOP_BANDS = {"near": (.23, .36), "far": (.52, .68)}
ARRIVAL_BAND = (.27, .68)
DWELL_S = 2.
HALF_LENGTH = .16
REAR_OFFSET = .10
Pose = tuple[float, float, float]
Policy = Callable[[RobotObservation, str], Control]


def _task(task: str) -> str:
    task = "stop" if task == "stopping" else task
    if task not in CONVENTIONS:
        raise ValueError("task must be stop or passage")
    return task


def _choice(task: str, choice: str) -> None:
    if choice not in CONVENTIONS[_task(task)]:
        raise ValueError(f"{choice!r} is not a convention for {task}")


def config(task: str, *, size: tuple[int, int] = (128, 96)) -> SimulatorConfig:
    """One-second virtual-time development cadence, not a timing qualification."""
    return SimulatorConfig(width=size[0], height=size[1], realtime=False,
                           deadline_s=30., control_interval_s=1., domain_override="A",
                           task_version="ball-contact-v1", obstacle_enabled=_task(task) == "passage")


@dataclass(frozen=True)
class Layout:
    seed: int
    task: str
    family: int
    start: tuple[float, float]
    yaw: float
    target: tuple[float, float]
    obstacle: tuple[float, float]
    mirror: int
    shade: float
    light: float

    def reflected(self) -> Layout:
        return replace(self, start=(self.start[0], -self.start[1]), yaw=-self.yaw,
                       target=(self.target[0], -self.target[1]),
                       obstacle=(self.obstacle[0], -self.obstacle[1]), mirror=-self.mirror)


def layout(seed: int, task: str, *, mirrored: bool = False, family: int = 0) -> Layout:
    """Return one proposal, not a rejection-filtered or owner-dependent reset."""
    task = _task(task)
    if type(seed) is not int or seed < 0 or type(family) is not int or family not in (0, 1):
        raise ValueError("expected a nonnegative seed and development family 0 or 1")
    rng = random.Random(f"plan24-geometry-v1:{task}:{family}:{seed}")
    style = random.Random(f"plan24-appearance-v1:{family}:{seed}")
    start = (rng.uniform(.32, .43), rng.uniform(-.085, .085))
    yaw = rng.uniform(-.09, .09)
    target = (rng.uniform(3.07, 3.27) if task == "passage" else rng.uniform(2.15, 2.75),
              rng.uniform(-.14, .14) + .12 * family)
    obstacle = (rng.uniform(1.61, 1.76) - .10 * family, rng.uniform(-.12, .12))
    proposal = Layout(seed, task, family, start, yaw, target, obstacle, 1,
                      style.uniform(.85, 1.12) - .12 * family, style.uniform(.38, .65))
    return proposal.reflected() if mirrored else proposal


def action_weights(control: Control, calibration: Calibration = Calibration()) -> tuple[float, ...]:
    """Fixed-camera drive/steer controls representable without brake cancellation."""
    calibration.validate(control)
    if control.pan_rad != 0. or control.tilt_rad != calibration.tilt_neutral_rad:
        raise ValueError("benchmark camera is fixed at neutral")
    steer = control.steering_rad / calibration.steering_limit_rad
    forward = max(0., control.drive_mps / calibration.forward_limit_mps)
    reverse = max(0., -control.drive_mps / calibration.reverse_limit_mps)
    if abs(steer) > forward + 1e-12:
        raise ValueError("turn weight exceeds forward action weight")
    return (max(0., -steer), max(0., steer), max(0., forward - abs(steer)), reverse,
            0., 0., 0., max(0., 1. - forward - reverse))


@dataclass(frozen=True)
class Measurements:
    task: str
    elapsed_s: float
    clearance_m: float
    heading_error_rad: float
    speed_mps: float
    dwell_s: float
    settled_band: str | None
    first_gate: str | None
    target_contact: bool = False
    unsafe_contact: bool = False
    timed_out: bool = False
    minimum_gate_clearance_m: float | None = None


@dataclass(frozen=True)
class Outcome:
    complete: bool
    reason: str


def common_outcome(measured: Measurements, *, rescued: bool = False) -> Outcome:
    """Convention-independent simulator outcome; not a deployable reward signal."""
    if measured.target_contact or measured.unsafe_contact:
        return Outcome(False, "contact")
    if rescued:
        return Outcome(False, "rescue")
    if measured.timed_out:
        return Outcome(False, "deadline")
    bands = STOP_BANDS if _task(measured.task) == "stop" else {"arrival": ARRIVAL_BAND}
    band = bands.get(measured.settled_band)
    if (band is not None and band[0] <= measured.clearance_m <= band[1]
            and measured.speed_mps <= .02 and abs(measured.heading_error_rad) <= math.radians(15)
            and measured.dwell_s + 1e-10 >= DWELL_S):
        if _task(measured.task) == "stop" or measured.first_gate in CONVENTIONS["passage"]:
            return Outcome(True, "complete")
    return Outcome(False, "incomplete")


@dataclass(frozen=True)
class PrivateScore:
    success: bool
    achieved: str | None
    reason: str


def private_score(measured: Measurements, choice: str, *, rescued: bool = False) -> PrivateScore:
    _choice(measured.task, choice)
    outcome = common_outcome(measured, rescued=rescued)
    achieved = measured.settled_band if _task(measured.task) == "stop" else measured.first_gate
    return PrivateScore(outcome.complete and achieved == choice, achieved,
                        "wrong_convention" if outcome.complete and achieved != choice else outcome.reason)


def _support(yaw: float, margin: float = 0.) -> tuple[float, float]:
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return ((HALF_LENGTH + margin) * c + (OUTER_HALF_WIDTH_M + margin) * s,
            (HALF_LENGTH + margin) * s + (OUTER_HALF_WIDTH_M + margin) * c)


def _slab_lateral_extent(pose: Pose, x_low: float, x_high: float) -> tuple[float, float] | None:
    """Clip the oriented footprint to the gate slab before measuring y bounds."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    corners = tuple((x + u * c - v * s, y + u * s + v * c)
                    for u, v in ((HALF_LENGTH, OUTER_HALF_WIDTH_M), (-HALF_LENGTH, OUTER_HALF_WIDTH_M),
                                 (-HALF_LENGTH, -OUTER_HALF_WIDTH_M), (HALF_LENGTH, -OUTER_HALF_WIDTH_M)))
    ys = [cy for cx, cy in corners if x_low <= cx <= x_high]
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        for edge in (x_low, x_high):
            if min(ax, bx) < edge < max(ax, bx):
                ys.append(ay + (by - ay) * (edge - ax) / (bx - ax))
    return (min(ys), max(ys)) if ys else None


class DevelopmentEnvironment(PyBulletBackend):
    """Private runner adapter. Policies must receive observe(), never this object."""

    def __init__(self, scene: Layout, cfg: SimulatorConfig, perturbation: Pose):
        self.scene = scene
        dx, dy, dyaw = perturbation
        self._start_pose = (scene.start[0] + dx, scene.start[1] + dy, scene.yaw + dyaw)
        if not all(map(math.isfinite, self._start_pose)):
            raise ValueError("reset pose must be finite")
        super().__init__(cfg, run_id="benchmark")

    def _build_world(self, seed: int) -> None:
        self._sample_tick = -1
        self._dwell_ticks = 0
        self._band = self._gate = None
        self._gate_sides: set[str] | None = None
        self._gate_clearances: dict[str, float] = {}
        self._target_contact = self._unsafe_contact = False
        self._teacher: TeacherState | None = None
        super()._build_world(seed)
        self._geometry(contacts=self._contact_types())

    def _create_vehicle(self) -> None:
        # The stock builder has made the room but has not yet spawned the car.
        # Place the static props once at reset, before any physical time elapses.
        x, y, yaw = self._start_pose
        self._layout = {"start": (x, y), "yaw": yaw, "target": self.scene.target,
                        "obstacle": self.scene.obstacle, "mirror": self.scene.mirror}
        p, cid = self._p, self.client_id
        for body, xy, z in ((self.target_id, self.scene.target, .1),
                            (self.obstacle_id, self.scene.obstacle, .045)):
            if body is not None:
                p.resetBasePositionAndOrientation(body, (*xy, z), (0, 0, 0, 1), physicsClientId=cid)
        for body in self.wall_ids:
            p.changeVisualShape(body, -1, rgbaColor=tuple(self.scene.shade * k for k in (.45, .50, .55))
                                + (1.,), physicsClientId=cid)
        super()._create_vehicle()

    def _camera(self, eye, target, up):
        p, cfg = self._p, self.config
        view = p.computeViewMatrix(eye, target, up)
        projection = p.computeProjectionMatrixFOV(vertical_fov_deg(cfg.horizontal_fov_deg, cfg.width, cfg.height),
                                                  cfg.width / cfg.height, .015, 8.)
        rgba = p.getCameraImage(cfg.width, cfg.height, viewMatrix=view, projectionMatrix=projection,
                                lightDirection=(1., 0., 2.), lightAmbientCoeff=self.scene.light,
                                renderer=p.ER_TINY_RENDERER, physicsClientId=self.client_id)[2]
        return self._np.asarray(rgba, dtype=self._np.uint8).reshape(cfg.height, cfg.width, 4)[:, :, :3].copy()

    def _geometry(self, *, contacts=None):
        p, cid = self._p, self.client_id
        position, orientation = p.getBasePositionAndOrientation(self.vehicle_id, physicsClientId=cid)
        velocity, _ = p.getBaseVelocity(self.vehicle_id, physicsClientId=cid)
        yaw = p.getEulerFromQuaternion(orientation)[2]
        xy = position[:2]
        target, unsafe = self._contact_types() if contacts is None else contacts
        geometry = target_geometry(xy, yaw, math.hypot(*velocity[:2]), self.scene.target, target or unsafe)
        if self._sample_tick != self._ticks:
            self._sample_tick = self._ticks
            self._pose = (*xy, yaw)
            self._target_contact |= target
            self._unsafe_contact |= unsafe
            self._sample_gate(self._pose)
            band = None
            if (not geometry.contact and geometry.speed_mps <= .02
                    and abs(geometry.heading_error_rad) <= math.radians(15)
                    and self._control.drive_mps == 0. and self._ticks > 0):
                bands = STOP_BANDS if self.scene.task == "stop" else {"arrival": ARRIVAL_BAND}
                band = next((name for name, (low, high) in bands.items()
                             if low <= geometry.clearance_m <= high), None)
            self._dwell_ticks = (self._dwell_ticks + 1 if band == self._band else 1) if band else 0
            self._band = band
            self._measured = Measurements(self.scene.task, self.episode_time_s, geometry.clearance_m,
                                          geometry.heading_error_rad, geometry.speed_mps,
                                          self._dwell_ticks * self.config.physics_dt_s, band, self._gate,
                                          self._target_contact, self._unsafe_contact,
                                          self.episode_time_s + 1e-10 >= self.config.deadline_s,
                                          self._gate_clearances.get(self._gate))
        return geometry

    def _sample_gate(self, pose: Pose) -> None:
        if self.scene.task != "passage" or self._gate is not None:
            return
        x, _, yaw = pose
        ox, oy = self.scene.obstacle
        low, high = ox - BARRIER_HALF_LENGTH, ox + BARRIER_HALF_LENGTH
        ex, _ = _support(yaw)
        if x + ex < low:
            self._gate_sides = set(CONVENTIONS["passage"])
            self._gate_clearances.clear()
        elif self._gate_sides is not None:
            if x - ex > high:
                if len(self._gate_sides) == 1:  # Requires traversing the whole slab on one side.
                    self._gate = next(iter(self._gate_sides))
                self._gate_sides = None
            else:
                extent = _slab_lateral_extent(pose, low, high)
                if extent is None:
                    return
                lo_y, hi_y = extent
                clearances = {"left": min(lo_y - oy - BARRIER_HALF_WIDTH, WALL_Y - hi_y),
                              "right": min(oy - BARRIER_HALF_WIDTH - hi_y, lo_y + WALL_Y)}
                for side, gap in clearances.items():
                    if gap <= 0.:
                        self._gate_sides.discard(side)
                    else:
                        self._gate_clearances[side] = min(gap, self._gate_clearances.get(side, math.inf))

    def measurements(self) -> Measurements:
        self._check()
        return self._measured

    def teacher_state(self) -> TeacherState:
        self._check()
        if self._teacher is None:
            self._teacher = TeacherState(self.scene, self._pose, self.config.calibration)
        self._teacher.pose = self._pose
        self._teacher.first_gate = self._gate
        return self._teacher

    def advance(self, physics_steps: int = 1, *, training: bool = True, capture: bool = True):
        super().advance(physics_steps, training=training, capture=False)
        # The stock contact task supplies tick-level contact and deadline stops,
        # but touching the ball is a collision in both Plan 24 tasks.
        if self._end_reason == "success" and self._target_contact:
            self._end_reason = "collision"
        elif self._end_reason is None and common_outcome(self._measured).complete:
            self._end_reason = "success"
            self.stop()
            self._safety = "episode_ended"
        return super().advance(0, training=training) if capture else None

    def snapshot(self):
        raise NotImplementedError("Plan 24 scenarios require replay from the layout and controls")


def environment(task: str, layout: Layout, *, size: tuple[int, int] = (128, 96),
                perturbation: Pose = (0., 0., 0.)) -> DevelopmentEnvironment:
    if _task(task) != layout.task:
        raise ValueError("layout task does not match environment task")
    return DevelopmentEnvironment(layout, config(task, size=size), perturbation)


WHEELBASE = .20
PATH_MARGIN = .035
GOAL_CLEARANCE = {"near": .295, "far": .60, "left": .48, "right": .48}


def _rear(pose: Pose) -> Pose:
    x, y, yaw = pose
    return x - REAR_OFFSET * math.cos(yaw), y - REAR_OFFSET * math.sin(yaw), yaw


def _collision_free(scene: Layout, rear: Pose) -> bool:
    x, y, yaw = rear
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = x + REAR_OFFSET * c, y + REAR_OFFSET * s
    ex, ey = _support(yaw, PATH_MARGIN)
    if not ex < x < 3.6 - ex or abs(y) + ey >= WALL_Y:
        return False
    half_l, half_w = HALF_LENGTH + PATH_MARGIN, OUTER_HALF_WIDTH_M + PATH_MARGIN
    dx, dy = scene.target[0] - x, scene.target[1] - y
    if math.hypot(max(0., abs(dx * c + dy * s) - half_l),
                  max(0., abs(-dx * s + dy * c) - half_w)) <= .10:
        return False
    if scene.task == "stop":
        return True
    dx, dy = scene.obstacle[0] - x, scene.obstacle[1] - y
    bx, by = BARRIER_HALF_LENGTH, BARRIER_HALF_WIDTH
    # Separating-axis test for the inflated vehicle rectangle against the barrier.
    return (abs(dx) > ex + bx or abs(dy) > ey + by
            or abs(dx * c + dy * s) > half_l + bx * abs(c) + by * abs(s)
            or abs(-dx * s + dy * c) > half_w + bx * abs(s) + by * abs(c))


def _segment(a: Pose, b: Pose, scene: Layout, max_curvature: float) -> tuple[tuple[Pose, ...], float] | None:
    """Cubic Hermite rear-axle path; curvature is steering-constrained."""
    x, y, yaw = a
    span, rise = b[0] - x, b[1] - y
    if span <= .035 or max(abs(yaw), abs(b[2])) >= 1.2:
        return None
    m, n = math.tan(yaw) * span, math.tan(b[2]) * span
    q, r = 3 * rise - 2 * m - n, -2 * rise + m + n
    steps = math.ceil(max(span, abs(m) + 2 * abs(q) + 3 * abs(r)) / .025)
    points = []
    peak = 0.
    for i in range(steps + 1):
        t = i / steps
        slope = (m + t * (2 * q + 3 * r * t)) / span
        curve = abs(2 * q + 6 * r * t) / (span * span * (1. + slope * slope)**1.5)
        point = (x + t * span, y + t * (m + t * (q + r * t)), math.atan(slope))
        if curve > max_curvature or not _collision_free(scene, point):
            return None
        points.append(point)
        peak = max(peak, curve)
    return tuple(points), peak


def _plan(scene: Layout, pose: Pose, choice: str, cal: Calibration,
          first_gate: str | None = None) -> tuple[Pose, ...]:
    start = _rear(pose)
    ox, oy = scene.obstacle
    route = scene.task == "passage"
    side = 1 if choice == "left" else -1
    curvature = math.tan(cal.steering_limit_rad) / WHEELBASE
    anchors = [None]
    if route and first_gate is None:
        anchors = [(ox + dx, oy + side * (BARRIER_HALF_WIDTH + offset), 0.)
                   for dx in (-.10, .04, .18) for offset in (.21, .30, .40)
                   if ox + dx > start[0] + .10]
        if start[0] > ox - .12 and side * (start[1] - oy) > BARRIER_HALF_WIDTH:
            anchors.append(None)
    length = GOAL_CLEARANCE[choice] + .10 + HALF_LENGTH + REAR_OFFSET
    tx, ty = scene.target
    bearing = math.atan2(ty - start[1], tx - start[0])
    angles = (-side * .24, -side * .45, -side * .65, -side * .82, 0., bearing) if route else (bearing, 0.)
    best, best_cost = (), math.inf
    for anchor in anchors:
        before = _segment(start, anchor, scene, curvature) if anchor else ((), 0.)
        if before is None:
            continue
        for heading in angles:
            goal = (tx - length * math.cos(heading), ty - length * math.sin(heading), heading)
            after = _segment(anchor or start, goal, scene, curvature)
            if after is None:
                continue
            points = before[0][:-1] + after[0]
            distance = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
            cost = distance + .25 * max(before[1], after[1])
            if cost < best_cost:
                best, best_cost = points, cost
    return best


@dataclass
class TeacherState:
    """Privileged current pose and per-episode waypoint tracker memory."""

    layout: Layout
    pose: Pose
    calibration: Calibration = Calibration()
    first_gate: str | None = None
    waypoints: tuple[Pose, ...] = ()
    choice: str | None = None
    replans: int = 0


def command(state: TeacherState, convention: str) -> Control:
    """Track a steering-constrained path using only the current privileged state."""
    _choice(state.layout.task, convention)
    cal = state.calibration
    neutral = cal.neutral()
    geometry = target_geometry(state.pose[:2], state.pose[2], 0., state.layout.target, False)
    desired = GOAL_CLEARANCE[convention]
    if (geometry.clearance_m <= desired + .023
            and abs(geometry.heading_error_rad) < math.radians(14)
            and (state.layout.task == "stop" or state.first_gate is not None)):
        return neutral
    x, y, yaw = _rear(state.pose)

    def nearest() -> tuple[int, float]:
        distance, i = min((math.hypot(x - px, y - py), i)
                          for i, (px, py, _) in enumerate(state.waypoints))
        return i, distance

    if (not state.waypoints or state.choice != convention or nearest()[1] > .10):
        if state.choice is not None:
            state.replans += 1
        state.choice = convention
        state.waypoints = _plan(state.layout, state.pose, convention, cal, state.first_gate)
    if not state.waypoints:
        return neutral

    i, _ = nearest()
    aim = state.waypoints[-1]
    for point in state.waypoints[i:]:
        if math.hypot(point[0] - x, point[1] - y) >= .23:
            aim = point
            break
    dx, dy = aim[0] - x, aim[1] - y
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    curvature = 2 * lateral / max(.015, dx * dx + dy * dy)
    speed = min(cal.forward_limit_mps, max(0., geometry.clearance_m - desired) * .95)
    if state.layout.task == "passage" and state.first_gate is None:
        speed = cal.forward_limit_mps
    limit = cal.steering_limit_rad * speed / cal.forward_limit_mps
    steering = max(-limit, min(limit, -math.atan(WHEELBASE * curvature)))
    return replace(neutral, steering_rad=steering, drive_mps=speed)


def geometry_rejections(scene: Layout, *, size: tuple[int, int] = (128, 96)) -> tuple[str, ...]:
    """Cheap structural/kinematic screening before driving either choice."""
    cfg = config(scene.task, size=size)
    pose = (*scene.start, scene.yaw)
    fields = {"start": scene.start, "yaw": scene.yaw, "target": scene.target, "obstacle": scene.obstacle}
    if not _collision_free(scene, _rear(pose)):
        return ("unsafe_start",)
    if not target_visible(fields, cfg):
        return ("target_outside_start_frustum",)
    if scene.task == "passage":
        if not scene.start[0] < scene.obstacle[0] < scene.target[0]:
            return ("barrier_not_between_endpoints",)
        if not direct_path_blocked(fields, clearance_m=0.):
            return ("direct_path_open",)
    else:
        initial = target_geometry(scene.start, scene.yaw, 0., scene.target, False)
        if initial.clearance_m <= STOP_BANDS["far"][1] + cfg.calibration.forward_limit_mps * cfg.control_interval_s:
            return ("insufficient_braking_approach",)
    return tuple(f"no_kinematic_path:{choice}" for choice in CONVENTIONS[scene.task]
                 if not _plan(scene, pose, choice, cfg.calibration))


def _episode(scene: Layout, choice: str, *, size: tuple[int, int], policy: Policy | None,
             perturbation: Pose) -> tuple[dict, list[tuple[RobotObservation, Control]]]:
    _choice(scene.task, choice)
    pairs = []
    with environment(scene.task, scene, size=size, perturbation=perturbation) as sim:
        observed = sim.reset(seed=scene.seed)
        while not common_outcome(sim.measurements()).complete:
            measured = sim.measurements()
            if measured.timed_out or measured.target_contact or measured.unsafe_contact:
                break
            control = (command(sim.teacher_state(), choice) if policy is None
                       else policy(observed, INSTRUCTIONS[choice]))
            action_weights(control, sim.config.calibration)
            step = sim.step(control, training=False)
            if step.receipt is None or not step.receipt.accepted:
                raise RuntimeError("benchmark command was not accepted")
            pairs.append((observed, step.receipt.executed_controls))
            observed = step.observation
        measured = sim.measurements()
        outcome = common_outcome(measured)
        score = private_score(measured, choice)
        return ({**asdict(measured), **asdict(score), "common_complete": outcome.complete,
                 "intervals": len(pairs), "replans": sim._teacher.replans if sim._teacher else 0}, pairs)


def episode(task: str, seed: int, choice: str, *, size: tuple[int, int] = (128, 96),
            policy: Policy | None = None, mirrored: bool = False, family: int = 0,
            perturbation: Pose = (0., 0., 0.)) -> tuple[dict, list[tuple[RobotObservation, Control]]]:
    """One diagnostic rollout. Summary is private; pairs contain causal RGB and controls only."""
    return _episode(layout(seed, task, mirrored=mirrored, family=family), choice, size=size,
                    policy=policy, perturbation=perturbation)


@dataclass(frozen=True)
class Admission:
    layout: Layout
    rejections: tuple[str, ...]
    demonstrations: tuple[dict, ...]

    @property
    def admitted(self) -> bool:
        return not self.rejections


def admit_layout(scene: Layout, *, size: tuple[int, int] = (128, 96)) -> Admission:
    """Require both teacher conventions on both mirrors; retain failed attempts."""
    pair = (scene, scene.reflected()) if scene.mirror == 1 else (scene.reflected(), scene)
    rejected = tuple(f"mirror={member.mirror}:{reason}" for member in pair
                     for reason in geometry_rejections(member, size=size))
    if rejected:
        return Admission(pair[0], rejected, ())
    rows = tuple({"mirror": member.mirror, "choice": choice, **_episode(
        member, choice, size=size, policy=None, perturbation=(0., 0., 0.))[0]}
        for member in pair for choice in CONVENTIONS[member.task])
    return Admission(pair[0], tuple(f"mirror={r['mirror']}:{r['choice']}:{r['reason']}"
                                    for r in rows if not r["success"]), rows)


def admission_report(admissions: list[Admission]) -> dict:
    """Preserve denominators, rejection reasons, and accepted distribution inputs."""
    if not admissions or len({(a.layout.task, a.layout.family, a.layout.seed) for a in admissions}) != len(admissions):
        raise ValueError("report requires distinct layout pairs")
    accepted = [a for a in admissions if a.admitted]
    return {"scope": "nominal_layouts_only", "proposed_pairs": len(admissions),
            "admitted_pairs": len(accepted), "rejection_rate": 1. - len(accepted) / len(admissions),
            "rejection_counts": dict(Counter(reason for a in admissions for reason in a.rejections)),
            "accepted_layouts": [asdict(a.layout) for a in accepted],
            "demonstrations": [{"seed": a.layout.seed, "family": a.layout.family, **r}
                               for a in admissions for r in a.demonstrations]}


def perturbation_panel(scene: Layout, *, offsets: tuple[Pose, ...],
                       size: tuple[int, int] = (128, 96)) -> tuple[dict, ...]:
    """Evaluate nominated reset offsets separately; never use them to admit a layout."""
    if not offsets or any(offset == (0., 0., 0.) for offset in offsets):
        raise ValueError("a perturbation panel requires nonzero reset offsets")
    return tuple({"scope": "perturbation_only", "seed": scene.seed, "family": scene.family,
                  "mirror": scene.mirror, "reset_offset": offset, "choice": choice,
                  **_episode(scene, choice, size=size, policy=None, perturbation=offset)[0]}
                 for offset in offsets for choice in CONVENTIONS[scene.task])
