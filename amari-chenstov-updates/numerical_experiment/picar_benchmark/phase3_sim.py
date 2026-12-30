"""Simulator-only Phase 3 rollout; teacher and scorer are outside the learner."""

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
import torch

from src.robotics.protocol import RobotCommand

from . import foundation as visual, generic, teacher, teaching, timing_runtime
from .phase3_types import Frame, Transition, project
from . import phase3_a_actions


PRIMITIVES = {**teaching.OPTIONS, "dock": ("near", "far")}
EPS = 1e-5


def canonical(control):
    return teacher.action_weights(control)


def from_weights(weights):
    left, right, forward, reverse = weights[:4]
    return visual.decode([right - left, left + right + forward - reverse])


def log_odds(weights):
    p = EPS + (1. - 8 * EPS) * torch.tensor(weights, dtype=torch.float32)
    return p[:-1].log() - p[-1].log()


def docking_camera(rgb):
    """Keep saturated red ball pixels separate from yellow bay markings."""
    r, g, b = rgb.astype(np.int16, copy=False).transpose(2, 0, 1)
    red = (r >= 60) & (r - g >= 32) & (r - b >= 32) & (5 * g <= 2 * r)
    yellow = (r >= 65) & (g >= 50) & (r - b >= 32) & (g - b >= 24) & (r - g < 45)
    columns = np.flatnonzero(red.any(axis=0))
    marker_rows, _ = np.nonzero(yellow)
    ball = (int(columns[-1] - columns[0] + 1) / rgb.shape[1]) if len(columns) else None
    marker = float(np.quantile(marker_rows, .9) / rgb.shape[0]) if len(marker_rows) >= 6 else None
    return ball, marker


def proposal_frame(context, obs, route, *, dock_sensor=False):
    context.observe(obs)
    pairs = [context.predict(primitive) for primitive in PRIMITIVES[route]]
    rgb = generic.rgb(obs).astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    red = np.flatnonzero(((r >= 60) & (r - g >= 32) & (r - b >= 32)).any(axis=0))
    blue = np.flatnonzero(((b >= 65) & (b - g >= 24) & (b - r >= 25)).any(axis=0))
    ball, marker = docking_camera(rgb) if route == "dock" and dock_sensor else (None, None)
    return Frame(route, torch.stack([h.cpu() for h, _ in pairs]),
                 torch.from_numpy(np.stack([visual.encode(u) for _, u in pairs])),
                 (int(red[-1] - red[0] + 1) / obs.width if len(red) else 0.),
                 (float((blue[0] + blue[-1] + 1) / obs.width - 1) if len(blue) else None),
                 obs.physical_time_s, marker, ball)


def public_reward(before, after, *, bumper=False):
    """Symmetric RGB progress, clock cost, and an undifferentiated bumper signal."""
    gain = min(1., after.red_span / .075) - min(1., before.red_span / .075)
    return .10 * gain - .002 * (after.elapsed_s - before.elapsed_s) - .10 * int(bumper)


def executed_label(receipt, capture, weights, *, fresh):
    """Never infer hidden action logits from a physical observation."""
    if (receipt is None or not fresh or not receipt.accepted or receipt.duplicate
            or receipt.observation_id != capture.observation_id or receipt.run_id != capture.run_id
            or receipt.session_id != capture.session_id
            or not np.allclose(visual.encode(receipt.executed_controls), visual.encode(from_weights(weights)),
                               rtol=0., atol=2e-7)):
        return None
    return torch.from_numpy(visual.encode(receipt.executed_controls))


class AuditedSchedule(timing_runtime.Schedule):
    """The existing lease rules, with the actual first delivery receipt exposed."""

    def __init__(self, env):
        super().__init__(env)
        self.current_receipt = None
        self.after_issue = None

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
        issued = RobotCommand(self.env.run_id, self.env.session_id, self.sequence + 1,
                              captured.observation_id, control, self.env.time_s, duration, deadline * self.dt)
        receipt = self.env.command(issued)
        if not receipt.accepted or receipt.duplicate:
            raise RuntimeError(f"Unexpected command receipt: {receipt.safety_status}")
        if not refresh:
            self.current_receipt = receipt
        self.sequence += 1
        self.last, self.deadline = proposal, deadline
        self.renewals += int(refresh)
        if not refresh and self.after_issue is not None:
            self.after_issue()
        return True

    def frame(self, capture, control, lag, *, after_issue=None):
        self.current_receipt = None
        self.after_issue = after_issue
        if lag < self.refresh:
            return super().frame(capture, control, lag)
        # The old action may only be refreshed until its captured image ages
        # out. Do not inject a late control or advance past its stale lease.
        start = self.ticks
        for j in range(0, min(lag, self.period), self.refresh):
            self.advance_to(start + j)
            if timing_runtime.terminal(self.env.measurements()) or not self.armed:
                return None
            if self.last is not None and not self.apply(self.last, refresh=True):
                return None
        self.advance_to(start + min(lag, self.period))
        if not timing_runtime.terminal(self.env.measurements()):
            self.expire()
        return None


def attention_opportunity(slot, phase):
    if phase == "teach":
        return slot < 2100 and slot // 30 % 4 == 0 and slot // 120 < 16
    return phase == "dock" and slot < 600 and slot // 30 % 5 == 0


def fit_spill_s(period_s, delivery_s, fit_s):
    """Unfinished work at the next capture, not the time already overlapped."""
    return max(0., delivery_s + fit_s - period_s)


def rollout(model, device, scene, choice, agent, seed, *, phase, first_tick=0, limit=30,
            docking=False, teach=False, train=False, retain=False, issue_first=False, demonstrate=False):
    """One bounded episode. Scalar reward never receives the requested preference."""
    if teach and not train:
        raise ValueError("Teacher cannot be enabled during frozen evaluation")
    if demonstrate and (not docking or teach or train or not retain or phase != "dock-calibration"):
        raise ValueError("Clean demonstrations are separate owner-independent docking calibration")
    dock_sensor = demonstrate or getattr(agent, "dock_sensor", False)
    cue = teaching.DOCK_CUE if docking else generic.CUE
    env = (teaching.DockEnvironment(scene, teacher.config("stop"), (0., 0., 0.)) if docking
           else teacher.environment(scene.task, scene))
    context = generic.StudentContext(model, device)
    rng = np.random.default_rng(seed)
    pending, all_rows = None, []
    traces, clocks = [], []
    fits, spills = [], []
    terminal_fit_s = 0.
    ticks = charged = invalid = late = trained = 0
    prior_learn_s = 0.
    takeover = False

    def learn(t):
        nonlocal trained
        if retain:
            all_rows.append(t)
        if train:
            agent.observe(t)
            trained += 1

    with env:
        obs = env.reset(seed=scene.seed)
        route = teaching.visible_task(obs, cue)
        sched = AuditedSchedule(env)
        current = None
        while ticks < limit and not timing_runtime.terminal(env.measurements()) and sched.armed:
            started = perf_counter()
            if current is None:
                current = proposal_frame(context, obs, route, dock_sensor=dock_sensor)
            chart = agent.propose(current, explore=train) if hasattr(agent, "propose") else None
            proposed = chart.control if chart is not None else agent.act(current, explore=train)
            target = visual.decode(project(torch.as_tensor(proposed).cpu()).tolist())
            service_s = perf_counter() - started + prior_learn_s
            clocks.append(service_s)
            watch = teach and attention_opportunity(first_tick + ticks, phase)
            if watch:
                charged += 1
                corrected = teacher.command(env.teacher_state(), choice)
                if ticks >= 1 and teaching.action_cost(corrected, target) >= .40:
                    takeover = True
            else:
                takeover = False
            command = teacher.command(env.teacher_state(), choice) if demonstrate else corrected if takeover else target
            if chart is not None and takeover:
                chart = phase3_a_actions.supervisor(current, command)
                command = visual.decode(chart.control.tolist())
            weights = canonical(command)
            lag = max(timing_runtime.delay_ticks("jitter", ticks, rng, sched.dt), round(service_s / sched.dt))
            fit_s, spill_s = 0., 0.
            if issue_first and train and pending is not None:
                slot_start = sched.ticks

                def fit_after_receipt():
                    nonlocal pending, fit_s, spill_s
                    issued = sched.ticks
                    started_fit = perf_counter()
                    learn(pending)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    fit_s = perf_counter() - started_fit
                    spill_s = fit_spill_s(sched.period * sched.dt, (issued - slot_start) * sched.dt, fit_s)
                    fits.append(fit_s)
                    spills.append(spill_s)
                    pending = None

                advanced = sched.frame(obs, from_weights(weights), lag, after_issue=fit_after_receipt)
            else:
                advanced = sched.frame(obs, from_weights(weights), lag)
            late += int(not sched.armed or service_s >= 1.)
            receipt = sched.current_receipt
            action = executed_label(receipt, obs, weights, fresh=True)
            invalid += int(receipt is not None and action is None)
            ticks += 1
            measured = env.measurements()
            terminal = timing_runtime.terminal(measured) or not sched.armed or ticks == limit
            after = env.observe() if advanced is None else advanced
            dt = after.physical_time_s - obs.physical_time_s
            started = perf_counter()
            next_frame = proposal_frame(context, after, route, dock_sensor=dock_sensor) if dt > 0 else current
            reward = public_reward(current, next_frame, bumper=measured.unsafe_contact or measured.target_contact)
            if pending is not None:
                if action is None and terminal:
                    pending = replace(pending, next_obs=next_frame,
                                      reward=pending.reward + pending.discount * reward, discount=0.)
                measured_fit = perf_counter()
                learn(pending)
                if issue_first and train and terminal:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    terminal_fit_s += perf_counter() - measured_fit
                pending = None
            if action is not None and dt > 0:
                residual = (phase3_a_actions.admitted_residual(current, chart, action) if chart is not None else
                            log_odds(weights) - log_odds(canonical(visual.decode(current.controls[0].tolist()))))
                pending = Transition(current, action, next_frame, reward,
                                     0. if terminal else .98 ** dt, takeover or demonstrate, residual,
                                     chart.source if chart is not None else None)
                if terminal:
                    measured_fit = perf_counter()
                    learn(pending)
                    if issue_first and train:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        terminal_fit_s += perf_counter() - measured_fit
                    pending = None
            trace = dict(tick=ticks - 1, capture=obs.observation_id, watched=bool(watch),
                         takeover=bool(takeover), proposed=visual.encode(target).tolist(), weights=weights,
                         reward=reward, lag_ticks=lag, sampled=action is not None and dt > 0)
            if demonstrate:
                trace["calibration_demo"] = True
            if chart is not None:
                trace.update(latent_source=chart.source, issued_residual=chart.residual.tolist(),
                             latent_matched=bool(action is not None and dt > 0))
            if receipt is not None:
                trace.update(sequence=receipt.sequence_id, delivered_capture=receipt.observation_id,
                             accepted=receipt.accepted, executed=visual.encode(receipt.executed_controls).tolist())
            if issue_first:
                trace.update(fit_after_issue_s=fit_s, fit_spill_s=spill_s)
            traces.append(trace)
            # Charge both the learner update and encoding done for the next
            # decision to its service time, without sleeping the simulator.
            prior_learn_s = perf_counter() - started + spill_s
            if terminal or advanced is None:
                break
            current, obs = next_frame, after
        measured = env.measurements()
        scored = teacher.private_score(measured, choice)
        if sched.lease_misses:
            scored = replace(scored, success=False, reason="lease_expired")
        result = dict(ticks=ticks, trained=trained, monitored_s=charged, p99_s=float(np.quantile(clocks, .99))
                    if clocks else 0., service_s=clocks, late=late, lease_misses=sched.lease_misses,
                    invalid=invalid, simulated_s=measured.elapsed_s, **asdict(scored),
                    common_success=teacher.common_outcome(measured).complete and not sched.lease_misses,
                    target_contact=measured.target_contact, unsafe_contact=measured.unsafe_contact,
                    public_route=route, trace=traces)
        if issue_first:
            result.update(fit_windows_s=fits, spill_windows_s=spills, terminal_fit_s=terminal_fit_s)
        return result, all_rows
