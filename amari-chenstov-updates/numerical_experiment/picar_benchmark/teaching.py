"""Small Phase 2 diagnostic: learn settings from delivered takeovers."""

from dataclasses import asdict

import numpy as np

from . import generic, teacher, timing_runtime


OPTIONS = {"stop": ("near", "far"), "passage": ("left", "right"), "dock": ("near", "far")}
DOCK_CUE = "Park at the marked dock."


class DockEnvironment(teacher.DevelopmentEnvironment):
    """A separate visible parking context; both candidate bays are marked."""

    def _create_vehicle(self):
        super()._create_vehicle()
        tx, ty = self.scene.target
        for lo, hi in teacher.STOP_BANDS.values():
            center, width = tx - .26 - (lo + hi) / 2, (hi - lo) / 2
            for side in (-1., 1.):
                self._box((width, .024, .001), (center, ty + side * .22, .002),
                          (.82, .66, .05, 1.), collision=False)


class Preferences:
    """One small persistent score per behavior; no private owner values."""

    def __init__(self, state=None):
        self.state = dict.fromkeys(OPTIONS, 0.) if state is None else dict(state)

    def choose(self, task):
        return OPTIONS[task][int(self.state[task] > 0)]

    def learn(self, task, evidence):
        # Bound the influence of highly correlated actions in a takeover.
        if evidence:
            self.state[task] += float(np.clip(np.sum(evidence), -4., 4.))


def visible_task(obs, cue):
    if cue == DOCK_CUE:
        return "dock"
    if cue != generic.CUE:
        raise ValueError("Unexpected public cue")
    return "passage" if generic.visible_barrier(obs) else "stop"


def action_cost(actual, predicted):
    # Relative control-scale disagreement; this is not a learned reward.
    return ((actual.drive_mps - predicted.drive_mps) / .06)**2 + (
        (actual.steering_rad - predicted.steering_rad) / .12)**2


def rollout(model, device, scene, true_choice, memory, rng, *, docking=False, coaching=False):
    cue = DOCK_CUE if docking else generic.CUE
    measures, commands, i, takeover = [], [], 0, False
    context = generic.StudentContext(model, device)
    env = (DockEnvironment(scene, teacher.config("stop"), (0., 0., 0.)) if docking
           else teacher.environment(scene.task, scene))
    with env:
        obs = env.reset(seed=scene.seed)
        route = visible_task(obs, cue)
        selected = memory.choose(route)
        options = OPTIONS[route]
        schedule = timing_runtime.Schedule(env)
        recorded_supervision = None
        while obs is not None and not timing_runtime.terminal(env.measurements()) and schedule.armed:
            context.observe(obs)
            policy_action = context.predict(selected)[1]
            proposal = policy_action
            if coaching:
                teacher_action = teacher.command(env.teacher_state(), true_choice)
                # Common availability rule depends on time, distance in actuator
                # space and public corrections, not the name of the private goal.
                if i >= 1 and action_cost(teacher_action, policy_action) >= .40:
                    takeover = True
                if takeover:
                    proposal = teacher_action
            lag = timing_runtime.delay_ticks("jitter", i, rng, schedule.dt)
            remaining_action = schedule.frame(obs, proposal, lag)
            delivered = schedule.last is not None and schedule.last[1].observation_id == obs.observation_id
            if coaching and takeover and delivered:
                executed = schedule.last[0]
                first, second = [context.predict(primitive)[1] for primitive in options]
                delta = action_cost(executed, first) - action_cost(executed, second)
                measures.append(float(np.clip(delta, -2., 2.)))
                if recorded_supervision is None:
                    recorded_supervision = i
                commands.append({"decision": i, "time_s": obs.physical_time_s,
                                 "capture_id": obs.observation_id, "accepted_sequence": schedule.sequence,
                                 "source": "takeover", "label": asdict(executed), "difference": measures[-1]})
            i += 1
            obs = remaining_action
        measured = env.measurements()
        private = asdict(teacher.private_score(measured, true_choice))
        if schedule.lease_misses:
            private.update(success=False, reason="lease_expired")
    if coaching:
        memory.learn(route, measures)
    return dict(**asdict(measured), **private, source="coach" if coaching else "unassisted",
                cue=cue, visible_task=route, selected=selected, selected_after=memory.choose(route),
                requested=true_choice, intervention_at=recorded_supervision,
                delivered_labels=len(commands), assistance=commands, observed_clock_s=measured.elapsed_s)
