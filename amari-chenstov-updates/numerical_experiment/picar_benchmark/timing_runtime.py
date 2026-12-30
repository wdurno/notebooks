"""Simulation-only timing model with bounded refresh and latched expiry."""

from dataclasses import asdict
import math
from time import perf_counter

from demo.picar.service import ServiceConfig
from src.robotics.protocol import RobotCommand

from . import teacher


LEASE_S = .45
REFRESH_S = .25
MAX_OBSERVATION_AGE_S = 1.25
PROFILES = ("nominal", "jitter")


def terminal(measured):
    return (measured.timed_out or measured.target_contact or measured.unsafe_contact
            or teacher.common_outcome(measured).complete)


class Schedule:
    """One simulator-local actuator clock; the high-level policy never sees it."""

    def __init__(self, env):
        physical = ServiceConfig()
        self.env = env
        self.dt = env.config.physics_dt_s
        self.period = round(env.config.control_interval_s / self.dt)
        self.refresh = round(REFRESH_S / self.dt)
        self.lease = round(LEASE_S / self.dt)
        self.max_age = round(MAX_OBSERVATION_AGE_S / self.dt)
        if not (0 < self.refresh < self.lease <= self.period and self.period % self.refresh == 0
                and self.lease * self.dt <= min(physical.max_command_duration_s,
                                                physical.max_expiry_ahead_s, physical.watchdog_s)):
            raise ValueError("Refresh must fit both the simulator clock and the default service limits")
        self.deadline = None
        self.armed = True
        self.last = None
        self.sequence = 0
        self.renewals = 0
        self.lease_misses = 0

    @property
    def ticks(self):
        return round(self.env.time_s / self.dt)

    def apply(self, proposal, *, refresh=False):
        if not self.armed:
            return False
        if self.deadline is not None and self.ticks >= self.deadline:
            self.expire()
            return False
        control, captured = proposal
        age_limit = round(captured.capture_time_s / self.dt) + self.max_age
        deadline = min(self.ticks + self.lease, age_limit)
        if deadline <= self.ticks:
            self.expire()
            return False
        duration = (deadline - self.ticks) * self.dt
        command = RobotCommand(self.env.run_id, self.env.session_id, self.sequence + 1,
                               captured.observation_id, control, self.env.time_s, duration, deadline * self.dt)
        receipt = self.env.command(command)
        if not receipt.accepted:
            raise RuntimeError(f"Invalid scheduled command: {receipt.safety_status}")
        self.sequence += 1
        self.last = proposal
        self.deadline = deadline
        self.renewals += int(refresh)
        return True

    def expire(self):
        if self.armed:
            self.armed = False
            self.lease_misses += 1
            self.env.stop()

    def advance_to(self, ticks):
        if ticks < self.ticks:
            raise ValueError("Command clock moved backwards")
        if self.deadline is not None and self.armed and ticks >= self.deadline:
            self.env.advance(self.deadline - self.ticks, training=False, capture=False)
            if not terminal(self.env.measurements()):
                self.expire()
            return
        self.env.advance(ticks - self.ticks, training=False, capture=False)

    def frame(self, capture, control, lag):
        start = self.ticks
        if not 0 <= lag < self.refresh:
            raise ValueError("Ordinary delivery lag must be smaller than the refresh interval")
        if lag:
            if self.last is not None and not self.apply(self.last, refresh=True):
                return None
            self.advance_to(start + lag)
        if terminal(self.env.measurements()) or not self.apply((control, capture)):
            return None
        for tick in range(start + self.refresh, start + self.period, self.refresh):
            self.advance_to(tick)
            if terminal(self.env.measurements()) or not self.apply(self.last, refresh=True):
                return None
        self.advance_to(start + self.period)
        return self.env.observe() if self.armed and not terminal(self.env.measurements()) else None


def delay_ticks(profile, index, rng, dt):
    if profile == "nominal":
        return 0
    if profile == "jitter":
        # A bounded, explicitly assumed timing distribution, not a measured
        # physical latency trace. Alternate light and heavy delivery delays.
        delay = rng.uniform(.10, .22) if index % 3 == 0 else rng.uniform(.01, .14)
        return round(delay / dt)
    raise ValueError(f"Unknown timing profile: {profile}")


def rollout(scene, choice, profile, rng, policy=None):
    rows = []
    service = []
    with teacher.environment(scene.task, scene) as env:
        obs = env.reset(seed=scene.seed)
        schedule = Schedule(env)
        while obs is not None and not terminal(env.measurements()) and schedule.armed:
            lag = delay_ticks(profile, len(rows), rng, schedule.dt)
            if policy is None:
                control = teacher.command(env.teacher_state(), choice)
            else:
                start = perf_counter()
                control = policy(obs, choice)
                service.append(perf_counter() - start)
            teacher.action_weights(control, env.config.calibration)
            before = schedule.sequence
            next_obs = schedule.frame(obs, control, lag)
            if schedule.sequence > before and not schedule.lease_misses:
                rows.append((obs, control))
            obs = next_obs
        measured = env.measurements()
        scored = asdict(teacher.private_score(measured, choice))
        if schedule.lease_misses:
            scored.update(success=False, reason="lease_expired")
        if not math.isfinite(measured.elapsed_s):
            raise RuntimeError("Invalid simulator clock")
        return {**asdict(measured), **scored, "choice": choice, "profile": profile,
                "decisions": len(rows), "command_receipts": schedule.sequence,
                "refresh_receipts": schedule.renewals, "lease_misses": schedule.lease_misses,
                "service_s": service}, rows
