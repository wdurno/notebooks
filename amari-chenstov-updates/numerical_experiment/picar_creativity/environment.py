"""Plan 22 layouts and contact accounting for the CPU simulator only."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
from functools import partial
import math
from types import FunctionType
from typing import Any

from src.robotics.curriculum import BARRIER_HALF_LENGTH, VEHICLE_HALF_LENGTH
from src.robotics.drift import smoothstep5
from src.robotics.protocol import RobotObservation, StepResult
from src.robotics.simulator import PyBulletBackend, SimulatorConfig
from src.robotics.spatial_curriculum import LAYOUT_VERSION, OUTER_HALF_WIDTH_M
from src.robotics.worker import SimulatorWorker, _worker_main


TOTAL_INTERVALS = 2048
FIXED_EXPOSURES = {"initial_A": 0., "mid_A": 1024., "final_A": 1536.}
CONTACT_SCHEMA_VERSION = 1
EVENT_REWARD_FIELDS = ("unsafe_contact_reward_raw", "success_reward_raw", "timeout_reward_raw")
CONTACT_KINDS = ("none", "target", "barrier", "wall", "wall_and_barrier", "unsafe")


def _exposure(n: float) -> float:
    if isinstance(n, bool) or not math.isfinite(n) or n < 0:
        raise ValueError("expected a finite nonnegative acquisition index")
    return float(n)


def _ramp(n: float, start: float, stop: float) -> float:
    return smoothstep5((n - start) / (stop - start))


def layout_difficulty(n: float) -> float:
    return _ramp(_exposure(n), 512, 1536)


def coaching_probability(n: float) -> float:
    """HR/HC advice availability for the fresh interval starting at n."""
    at = _exposure(n) + .5
    if at < 512:
        return .5 - .375 * _ramp(at, 256, 512)
    return .125 * (1. - _ramp(at, 512, 1536))


def exploration_scale(n: float) -> float:
    """Fraction of the calibrated log-odds adjustment for V/C/HC."""
    at = _exposure(n)
    if at < 1536:
        return 1. - .75 * _ramp(at, 512, 1536)
    return .25 * (1. - _ramp(at, 1536, TOTAL_INTERVALS))


def simulator_config(*, fixed: str | None = None, base: SimulatorConfig | None = None) -> SimulatorConfig:
    """Moving practice with fixed=None, or a strict Initial/Mid/Final-A panel.

    A curriculum override is in Plan 22 acquisition units, not Fix 12 units.
    Pass the authoritative fresh-interval count to reset for moving practice.
    """
    if fixed is not None and fixed not in FIXED_EXPOSURES:
        raise ValueError("fixed must be initial_A, mid_A, final_A or None")
    if base is None:
        base = SimulatorConfig(control_interval_s=1., width=320, height=240)
    return replace(base, task_version="ball-contact-v1", obstacle_enabled=True,
                   layout_version=LAYOUT_VERSION, domain_override="A", staged_curriculum=False,
                   total_training_intervals=TOTAL_INTERVALS, curriculum_total_intervals=TOTAL_INTERVALS,
                   curriculum_exposure_override=None if fixed is None else FIXED_EXPOSURES[fixed])


def episode_geometry(ep: dict[str, Any]) -> dict[str, Any]:
    """Summarize captured, privileged telemetry; never infer outcomes from reward signs."""
    layout = ep["layout"]["curriculum"]
    rows = ep["rows"]
    contacts = [row["timing"]["contact"] for row in rows]
    final = contacts[-1] if contacts else {}
    separation = final.get("first_contact_to_separation_s", -1.)
    events = {key: math.fsum(row[key] for row in contacts) for key in EVENT_REWARD_FIELDS}
    visual = (math.fsum(row["reward_parts"]["task"] for row in rows) - math.fsum(events.values())
              if rows and all("reward_parts" in row for row in rows) else None)
    return {"difficulty": layout["difficulty"], "blocked": layout["direct_path_blocked"],
            "all_straight_approaches_blocked": layout["all_straight_approaches_blocked"],
            "first_contact": CONTACT_KINDS[int(final.get("first_contact_code", 0.))],
            "passed_barrier": bool(final.get("passed_barrier", 0.)),
            "clean_passage": bool(final.get("clean_passage", 0.)),
            "clean_closest_approach_m": final.get("clean_closest_approach_m"),
            "first_contact_to_separation_s": separation if separation >= 0. else None,
            "useful_recovery": bool(final.get("useful_recovery", 0.)),
            "unsafe_contact_onsets": sum(int(row["unsafe_contact_onsets"]) for row in contacts),
            "unsafe_contact_s": math.fsum(row["unsafe_contact_s"] for row in contacts),
            "clean_success": any(row["clean_success"] for row in contacts),
            "recovered_success": any(row["recovered_success"] for row in contacts),
            "visual_reward_raw": visual, **events}


def _practice_mode(config: SimulatorConfig, practice: bool | None) -> bool:
    if practice is not None and type(practice) is not bool:
        raise ValueError("practice must be Boolean")
    return config.curriculum_exposure_override is None if practice is None else practice


class CreativityBackend(PyBulletBackend):
    """Extend Bullet without changing command expiry, camera or world physics.

    By default moving configurations allow recovery and fixed panels are strict.
    An explicit practice flag is useful for disposable branches at fixed layouts.
    The per-advance training flag controls exposure only, not contact rules.
    """

    def __init__(self, config: SimulatorConfig | None = None, *, run_id: str = "creativity",
                 practice: bool | None = None):
        config = simulator_config() if config is None else config
        if (config.task_version != "ball-contact-v1" or config.layout_version != LAYOUT_VERSION
                or config.domain_override != "A" or config.staged_curriculum or not config.obstacle_enabled):
            raise ValueError("Plan 22 requires spatial Category A with the ball and barrier enabled")
        self.practice = _practice_mode(config, practice)
        self._tracking_contacts = False
        super().__init__(config, run_id=run_id)

    def _build_world(self, seed: int) -> None:
        self._unsafe_ticks: list[int] = []
        self._onset_ticks: list[int] = []
        self._first_separation_ticks: int | None = None
        self._first_contact_code = 0
        self._passed_barrier = self._clean_passage = False
        config = self.config
        exposure = self.exposure_intervals
        actual = exposure if config.curriculum_exposure_override is None else config.curriculum_exposure_override
        progress = min(1., max(0., (actual - 512.) / 1024.))
        # Reparametrize the existing sampler's normalized ramp, not its layout law.
        mapped = config.curriculum_total_intervals * (.125 + .75 * progress)
        self.config = replace(config, curriculum_exposure_override=mapped)
        try:
            super()._build_world(seed)
        finally:
            self.config = config
        self._layout["curriculum"].update(curriculum_exposure_intervals=actual,
                                           schedule_version="plan22-v1")
        self._clean_closest_approach_m = max(0., super()._geometry().clearance_m)

    def _physics_contacts(self) -> tuple[bool, bool]:
        return super()._contact_types()

    def _first_unsafe_kind(self) -> int:
        bodies = {contact[2] for contact in self._p.getContactPoints(bodyA=self.vehicle_id,
                                                                   physicsClientId=self.client_id)}
        barrier, wall = self.obstacle_id in bodies, any(body in bodies for body in self.wall_ids)
        kind = "wall_and_barrier" if barrier and wall else "barrier" if barrier else "wall" if wall else "unsafe"
        return CONTACT_KINDS.index(kind)

    def _contact_types(self) -> tuple[bool, bool]:
        target, unsafe = self._physics_contacts()
        if not self._tracking_contacts:
            return target, unsafe
        self._sampled_contacts = target, unsafe
        if not self._first_contact_code and (target or unsafe):
            self._first_contact_code = self._first_unsafe_kind() if unsafe else CONTACT_KINDS.index("target")
        if unsafe:
            # There is exactly one sample per advanced tick; a missing contact
            # on an intervening tick is necessary to rearm the next onset.
            if not self._unsafe_ticks or self._unsafe_ticks[-1] != self._ticks - 1:
                self._onset_ticks.append(self._ticks)
            self._unsafe_ticks.append(self._ticks)
            if self.practice:
                # Suppress both terminal contacts, not the collision physics.
                return False, False
        elif self._onset_ticks and self._first_separation_ticks is None:
            self._first_separation_ticks = self._ticks - self._onset_ticks[0]
        return target, unsafe

    def _geometry(self, *, contacts=None):
        if not self._tracking_contacts or contacts is None:
            return super()._geometry(contacts=contacts)
        geometry = super()._geometry(contacts=self._sampled_contacts)
        if not self._onset_ticks:
            self._clean_closest_approach_m = min(self._clean_closest_approach_m,
                                                 max(0., geometry.clearance_m))
        if not self._passed_barrier and not self._sampled_contacts[1]:
            position, orientation = self._p.getBasePositionAndOrientation(self.vehicle_id, physicsClientId=self.client_id)
            yaw = self._p.getEulerFromQuaternion(orientation)[2]
            # Enclose the planar chassis and steered wheels, then project onto arena x.
            support = VEHICLE_HALF_LENGTH * abs(math.cos(yaw)) + OUTER_HALF_WIDTH_M * abs(math.sin(yaw))
            far_face = self._layout["obstacle"][0] + BARRIER_HALF_LENGTH
            self._passed_barrier = position[0] - support > far_face
            self._clean_passage = self._passed_barrier and not self._onset_ticks
        return geometry

    def _outcome_metrics(self) -> dict[str, float]:
        separation = self._first_separation_ticks
        # Separation alone is not useful navigation: it must be followed by
        # the first full barrier clearance or by actual task success.
        useful = separation is not None and (self._end_reason == "success"
                                             or (self._passed_barrier and not self._clean_passage))
        return {"passed_barrier": float(self._passed_barrier), "clean_passage": float(self._clean_passage),
                "clean_closest_approach_m": self._clean_closest_approach_m,
                "first_contact_to_separation_s": -1. if separation is None else separation * self.config.physics_dt_s,
                "first_contact_code": float(self._first_contact_code),
                "useful_recovery": float(useful)}

    def advance(self, physics_steps: int = 1, *, training: bool = True,
                capture: bool = True) -> StepResult | None:
        previous_capture = self._last_result_ticks if self._ready else 0
        terminal_reported = self._terminal_reported if self._ready else False
        self._tracking_contacts = True
        try:
            result = super().advance(physics_steps, training=training, capture=capture)
        finally:
            self._tracking_contacts = False
        if result is None:
            return None
        onsets = len(self._onset_ticks) - bisect_right(self._onset_ticks, previous_capture)
        contact_ticks = len(self._unsafe_ticks) - bisect_right(self._unsafe_ticks, previous_capture)
        success = not terminal_reported and result.end_reason == "success"
        timeout = not terminal_reported and result.end_reason == "deadline"
        unsafe_raw = -25. * onsets
        success_raw = 100. if success else 0.
        timeout_raw = -1. if timeout else 0.
        raw = unsafe_raw + success_raw + timeout_raw
        # Fix 12's consumer applies b * abs(b) to this field, then divides by 10.
        bonus = math.copysign(math.sqrt(abs(raw)), raw)
        return replace(result, reward_components=replace(result.reward_components, terminal_bonus=bonus),
                       timing={**result.timing, **self._outcome_metrics(),
                               "unsafe_contact_onsets": float(onsets),
                               "unsafe_contact_s": contact_ticks * self.config.physics_dt_s,
                               "episode_unsafe_contact_onsets": float(len(self._onset_ticks)),
                               "episode_unsafe_contact_s": len(self._unsafe_ticks) * self.config.physics_dt_s,
                               "unsafe_contact_reward_raw": unsafe_raw,
                               "success_reward_raw": success_raw, "timeout_reward_raw": timeout_raw,
                               "clean_success": float(success and not self._onset_ticks),
                               "recovered_success": float(success and bool(self._onset_ticks))})

    def diagnostics(self) -> dict[str, Any]:
        diagnostic = super().diagnostics()
        success = self._end_reason == "success"
        return {**diagnostic, **self._outcome_metrics(), "practice": self.practice,
                "layout_difficulty": self._layout["curriculum"]["difficulty"],
                "first_contact": CONTACT_KINDS[self._first_contact_code],
                "unsafe_contact_onsets": len(self._onset_ticks),
                "unsafe_contact_s": len(self._unsafe_ticks) * self.config.physics_dt_s,
                "clean_success": success and not self._onset_ticks,
                "recovered_success": success and bool(self._onset_ticks)}

    def snapshot(self) -> dict[str, Any]:
        value = super().snapshot()
        value.pop("sha256")
        value.update(contact_schema_version=CONTACT_SCHEMA_VERSION, practice=self.practice)
        value["sha256"] = self._snapshot_hash(value)
        return value

    def restore(self, snapshot: dict[str, Any], *, capture: bool = False) -> RobotObservation | None:
        if (snapshot.get("contact_schema_version") != CONTACT_SCHEMA_VERSION
                or snapshot.get("practice") is not self.practice):
            raise ValueError("incompatible Plan 22 contact snapshot")
        # Tick-level contact history is reconstructed by the inherited event replay.
        super().restore(snapshot)
        # A branch may trim a terminal snapshot to an earlier, nonterminal frame.
        self._terminal_reported = self._terminal_reported and self._end_reason is not None
        return self.observe() if capture else None

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> CreativityBackend:
        backend = cls(SimulatorConfig.from_dict(snapshot["config"]), run_id=snapshot["run_id"],
                      practice=snapshot.get("practice"))
        try:
            backend.restore(snapshot)
        except BaseException:
            backend.close()
            raise
        return backend


def _creativity_worker_main(config, run_id, requests, replies, parent_pid, *, practice):
    # Inject only the backend, in a private namespace inside the spawned process.
    main = FunctionType(_worker_main.__code__, {**_worker_main.__globals__,
                        "PyBulletBackend": partial(CreativityBackend, practice=practice)})
    main(config, run_id, requests, replies, parent_pid)


class CreativityWorker(SimulatorWorker):
    """Same clock, IPC and snapshot envelope as the Fix 12 worker."""

    def __init__(self, config: SimulatorConfig | None = None, *, practice: bool | None = None, **kwargs):
        config = simulator_config() if config is None else config
        super().__init__(config, **kwargs)
        target = partial(_creativity_worker_main, practice=_practice_mode(config, practice))
        self._start_with_backend = FunctionType(SimulatorWorker.start.__code__,
                                                {**SimulatorWorker.start.__globals__, "_worker_main": target})

    def start(self) -> CreativityWorker:
        return self._start_with_backend(self)
