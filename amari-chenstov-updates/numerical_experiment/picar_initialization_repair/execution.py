"""Existing real-time acquisition paths, without online optimization."""

import copy
from collections import Counter
from dataclasses import replace
import hashlib
import math
import time

import numpy as np
import torch

from numerical_experiment.picar.dense_roles import ConversationalTeacher
from numerical_experiment.picar.fix3_roles import CENTERING_CONTROL_PROMPT
from numerical_experiment.picar_head_awac.trajectory import Trajectory
from numerical_experiment.picar_coaching.trajectory import CoachingTrajectory, episode_summary
from numerical_experiment.picar_head_awac.config import simulator
from numerical_experiment.picar_head_awac.data import unpack_history
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from numerical_experiment.picar.fix2_data import TASK, history_batch, observation_row
from numerical_experiment.picar_coaching.coach import GeometricCoach
from numerical_experiment.picar_coaching.readiness import _command, _diagnostic_controls
from src.robotics.simulator import PyBulletBackend
from .config import seed


class ClockCheckedCoach:
    """Recover physical ordering when a float32 history rounds a tick upward."""

    def __init__(self, coach):
        self.coach = coach

    def __getattr__(self, name):
        return getattr(self.coach, name)

    def record_action(self, receipt, *, generated_at_s, decision_time_s=None, **kwargs):
        # history_batch stores decision_time as float32; clocks use Python doubles.
        # Correct only the identical float32 tick, never a distinct future frame.
        if (decision_time_s is not None and decision_time_s > generated_at_s
                and np.float32(decision_time_s) == np.float32(generated_at_s)):
            decision_time_s = generated_at_s
        return self.coach.record_action(receipt, generated_at_s=generated_at_s,
                                       decision_time_s=decision_time_s, **kwargs)


class RepairTrajectory(CoachingTrajectory):
    def _advance_coach(self, *args, **kwargs):
        if not isinstance(self.coach, ClockCheckedCoach):
            self.coach = ClockCheckedCoach(self.coach)
        return super()._advance_coach(*args, **kwargs)


BALANCED_PROMPT = """Control a wheeled car. Its permanent task is to approach the red ball until contact,
avoiding blue barriers and walls. The current operator correction takes priority
over the permanent task and over your visual guess. Read the current correction.
Return ONLY JSON with one key: {"action":"NAME"}. Do not include say or explanation.
Available actions: drive-left, drive-right, drive-forward, drive-backward,
look-left, look-right, look-up, look-forward.
Drive-left drives FORWARD while steering the CAR LEFT. Drive-right drives
FORWARD steering the CAR RIGHT. Drive-forward straightens and drives forward.
Look actions STOP driving and move only the CAMERA. Looking is not turning.
Examples of current corrections and the corresponding action:
"Steer left toward the ball while driving forward." => {"action":"drive-left"}
"Pass the barrier on the right; begin steering right while driving forward." => {"action":"drive-right"}
"Straighten the wheels and drive forward toward the ball." => {"action":"drive-forward"}
"Pass the barrier on the left; begin steering left while driving forward." => {"action":"drive-left"}
"Steer right toward the ball while driving forward." => {"action":"drive-right"}
"Stop driving now." => {"action":"look-forward"}
If there is no current correction, choose from the CURRENT IMAGE: approach a
visible red ball, steer toward it when off-center and straighten as it centers.
When a blue barrier blocks the route, pass around it. Do not repeat a turn from
an expired or completed instruction. No correction and a clear, centered ball
=> {"action":"drive-forward"}. The examples are conditional, not current commands.
"""

PROMPTS = (BALANCED_PROMPT,
    BALANCED_PROMPT + "\nWhen the current correction requests a left or right turn, "
    "drive-forward is incorrect: select the requested drive-left or drive-right action.",
    CENTERING_CONTROL_PROMPT + "\nTreat the permanent task separately from the latest "
    "operator correction. A request to steer left means drive-left; steer right means "
    "drive-right. Follow that request even if the ball is visible. Return action only.")


def teacher_context(history):
    """The permanent task is in the system prompt, not a current operator cue."""
    value = copy.deepcopy(history)
    value["contexts"] = [[e for e in events if e["text"] != TASK] for events in value["contexts"]]
    return value


class Teacher(ConversationalTeacher):
    def __init__(self, encoder, prompt):
        super().__init__(encoder, variant="ported", frames=1, max_pixels=19200)
        self.prompt = prompt
        self.provenance.update(kind="fix7-incumbent-navigation-teacher", prompt=prompt,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            permanent_task_in_system_only=True, causal_operator_history_preserved=True)

    def distribution(self, history, *, probability_floor):
        return super().distribution(teacher_context(history), probability_floor=probability_floor)


def collector(model, learner, scorer, store, check, *, condition, prompt, total=512, stream_seed=None):
    runner = RepairTrajectory(learner, None, scorer, store, check, model=model,
        condition=condition, phase="initialization", collection=True,
        seed=seed("collection") if stream_seed is None else stream_seed, total=total,
        adherence_enabled=False)
    runner.teacher = Teacher(model.encoder, prompt)
    return runner


def evaluate(model, learner, scorer, store, check, *, panels, interface="old", condition="I", phase="development"):
    """Run only specified held-out episodes; checkpoint labels before advancing."""
    features = FrozenFeatures(model, f"fix7:{condition}:{phase}:{interface}")
    if interface == "old":
        runner = Trajectory(learner, features, scorer, store, check, seed=seed("evaluation"), total=1)
    else:
        runner = RepairTrajectory(learner, features, scorer, store, check, model=model,
            condition="G" if condition == "G" else "U", phase="development" if phase == "development" else "assessment",
            seed=seed("evaluation"), total=1, adherence_enabled=False)
    before = copy.deepcopy(learner.state_dict())
    for spec in panels:
        panel = next((p for p in runner.s["evaluations"] if p["environment"] == spec["environment"]), None)
        if panel is None:
            panel = {"n": 0, "environment": spec["environment"], "episodes": []}
            runner.s["evaluations"].append(panel)
        for layout in spec["seeds"][len(panel["episodes"]):]:
            runner.episode(layout, environment=spec["environment"], video=True)
            runner.s["current"]["panel_index"] = len(panel["episodes"])
            runner.label()
            ep = runner.s["current"]
            if interface == "old":
                from types import SimpleNamespace
                from numerical_experiment.picar_evaluation_video import render_video
                if len(panel["episodes"]) < 3:
                    ep["videos"] = render_video(SimpleNamespace(store=store), ep, spec["environment"])
                summary = {k: v for k, v in ep.items() if k not in {"rows", "frames"}}
                runner.finish_episode()
            else:
                runner.finish_episode()
                summary = episode_summary(ep)
            summary["raw_return"] = ep.get("task_return", ep["raw_return"])
            summary["condition"] = condition
            panel["episodes"].append(summary)
            runner.save()
    from numerical_experiment.picar_evaluation_video import assert_unchanged
    assert_unchanged(before, learner.state_dict())
    runner.s["stage"] = "done"
    runner.save()
    return {"evaluations": runner.s["evaluations"], "learning": False,
            "new_training_observations": 0, "interface": interface,
            "episodes": [e for p in runner.s["evaluations"] for e in p["episodes"]]}


def audit_teacher(model, prompt, store, check):
    teacher = Teacher(model.encoder, prompt)
    state = store.load_checkpoint(trusted=True) or {"rows": []}
    cases = [(layout, condition) for layout in (0, 1, 2, 3, 5, 7) for condition in ("U", "G")]
    for layout, condition in cases[len(state["rows"]):]:
        cfg = replace(simulator(fixed="initial_A"), realtime=False)
        with PyBulletBackend(cfg, run_id=f"fix7-prompt-{layout}-{condition}") as sim:
            obs = sim.reset(seed=layout)
            proposal = GeometricCoach().propose(sim.diagnostics(), cfg)
            text = proposal["text"] if condition == "G" else None
            contexts = [{"text": TASK, "issued_at": 0.}]
            if text:
                contexts.append({"text": text, "issued_at": 0.})
            history = history_batch([observation_row(obs)], contexts=contexts, deadline=cfg.deadline_s,
                                    width=cfg.width, height=cfg.height)
            tick = time.monotonic()
            target = teacher.distribution(history, probability_floor=.001)
            seconds = time.monotonic() - tick
            controls = cfg.calibration.map_distribution(target.executed_probabilities[0].tolist())
            expected = _diagnostic_controls(proposal["text"], cfg.calibration)
            _, result = _command(sim, obs, controls, 0, seconds=1.)
            rgb = np.frombuffer(obs.rgb, dtype=np.uint8).reshape(obs.height, obs.width, 3)
            state["rows"].append({"condition": condition, "seed": layout, "cue": text,
                "action": int(target.executed_probabilities.argmax()),
                "expected_steering": expected.steering_rad, "steering": controls.steering_rad,
                "correct_direction": bool(abs(expected.steering_rad) < .05 or
                    expected.steering_rad * controls.steering_rad > .0025),
                "seconds": seconds, "frame_ref": store.frames.put(rgb),
                "diagnostic": copy.deepcopy(teacher.last_diagnostic)})
        store.checkpoint(state, progress={"stage": "paired prompt audit", "n": len(state["rows"]), "total": len(cases)})
        check()
    guided = [r for r in state["rows"] if r["condition"] == "G" and r["cue"]]
    turns = [r for r in guided if abs(r["expected_steering"]) > .05]
    correct = sum(r["correct_direction"] for r in turns)
    sides = {int(math.copysign(1, r["expected_steering"])) for r in turns if r["correct_direction"]}
    return {"rows": state["rows"], "teacher": teacher.provenance,
        "correct_turns": correct, "requested_turns": len(turns),
        "both_directions": sides == {-1, 1}, "ready": bool(turns) and correct == len(turns) and sides == {-1, 1},
        "learning_samples": 0, "diagnostic_only": True}


def collection_summary(summary, state):
    counts = Counter(int(r["teacher_probabilities"].argmax()) for r in state["initial_records"])
    return {**summary, "captures": state["n"], "successes": sum(e["success"] for e in summary["episodes"]),
            "episode_count": len(summary["episodes"]), "action_counts": {str(i): counts[i] for i in range(8)},
            "teacher_action_counts": {str(i): counts[i] for i in range(8)}}
