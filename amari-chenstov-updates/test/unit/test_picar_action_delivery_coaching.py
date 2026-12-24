"""Bounded CPU coach history, passage and artifact contract checks."""

from copy import deepcopy
from dataclasses import asdict
import json
import math

import pytest

from numerical_experiment.picar_action_delivery import coaching
from numerical_experiment.picar_timely_coaching.coach import TimelyCoachConfig, TimelyGeometricCoach
from src.robotics.protocol import Control
from src.robotics.simulator import SimulatorConfig


CFG = SimulatorConfig(realtime=False, width=16, height=12, control_interval_s=1.,
                      task_version="ball-contact-v1", domain_override="A")


def diagnostic(now=0., position=(.5, 0.), yaw=0., controls=Control()):
    return {"position_m": (*position, .045), "orientation_xyzw": (0., 0., math.sin(yaw/2), math.cos(yaw/2)),
        "layout": {"start": (.5, 0.), "target": (2.9, 0.), "obstacle": (1.575, 0.)},
        "steering_gain": 1., "simulator_time_s": now, "executed_controls": asdict(controls),
        "geometry": {"speed_mps": abs(controls.drive_mps), "clearance_m": 2.}}


def stable(proposal):
    value = deepcopy(proposal)
    value["diagnostics"].pop("planning_elapsed_s", None)
    return value


def test_factory_preserves_existing_proposals_without_undocumented_correction():
    new, old = coaching.create_coach(), TimelyGeometricCoach()
    for now, position in ((0., (.5, 0.)), (1., (1.3, .5)), (2., (1.8, .5)), (3., (2.2, .35))):
        actual, expected = stable(new.propose(diagnostic(now, position), CFG)), stable(old.propose(diagnostic(now, position), CFG))
        assert actual["diagnostics"].pop("upstream_coach_version") == coaching.LEGACY_VERSION
        actual["diagnostics"]["coach_version"] = coaching.LEGACY_VERSION
        assert actual == expected


def test_coach_history_json_restart_is_detached_and_decisions_match():
    coach = coaching.create_coach()
    coach.propose(diagnostic(), CFG)
    checkpoint = json.loads(json.dumps(coach.state_dict(), allow_nan=False))
    restored = coaching.create_coach()
    restored.load_state_dict(checkpoint)
    checkpoint["state"]["route_points"][0][0] = 99.
    assert restored.state_dict()["state"]["route_points"][0][0] != 99.
    for now, position, yaw in ((1., (1.3, .5), .1), (2., (1.7, .5), 0.), (3., (2.2, .35), -.2)):
        d = diagnostic(now, position, yaw)
        assert stable(coach.propose(d, CFG)) == stable(restored.propose(d, CFG))
        assert coach.state_dict() == restored.state_dict()
    with pytest.raises(ValueError, match="incompatible"):
        restored.load_state_dict(TimelyGeometricCoach().state_dict())
    with pytest.raises(ValueError, match="incompatible"):
        coaching.create_coach(TimelyCoachConfig(beam_width=4)).load_state_dict(coach.state_dict())


@pytest.mark.parametrize("side", [-1, 1])
def test_beside_barrier_waypoint_is_not_terminal_and_both_sides_continue(side):
    coach = coaching.create_coach()
    d = diagnostic(position=(1.575, side*.5))
    proposal = coach.propose(d, CFG)
    assert proposal["text"] is not None
    assert proposal["maneuver"] != "stop"
    assert proposal["reason"] != "episode_ended"
    assert proposal["diagnostics"]["planned_controls"]["drive_mps"] > 0.
    assert coaching._phase(coach, d, CFG) == ("alongside", "left" if side == 1 else "right")
    after = diagnostic(position=(2.05, side*.5))
    assert coaching._phase(coach, after, CFG)[0] == "after"


def test_hazard_is_not_overridden_to_force_progress():
    coach = coaching.create_coach()
    d = diagnostic(position=(1.3, 0.), controls=Control(drive_mps=.2))
    proposal = coach.propose(d, CFG)
    assert proposal["maneuver"] == "stop"
    assert proposal["reason"] == "contact_before_command"
    assert proposal["diagnostics"]["planned_controls"]["drive_mps"] == 0.


class Store:
    def __init__(self, root):
        self.root = root
        self.completed = False
        self.state = None

    def load_checkpoint(self, *, trusted):
        assert trusted
        return deepcopy(self.state)

    def checkpoint(self, state, **kwargs):
        self.state = deepcopy(state)


def result(environment, seed, **kwargs):
    return {"environment": environment, "layout_seed": seed, "coach_version": coaching.VERSION,
        "trace": [{"proposal": {"reason": "brake_before_replanning"}}], "success": False,
        "stop_count": 2, "replan_count": 2, "timeout": True, "diagnostic_only": True}


def test_audit_preselected_panel_is_bounded_and_covers_each_difficulty():
    assert len(coaching.CASES) == coaching.MAX_EPISODES == 24
    assert coaching.DEADLINE_S == 20.
    assert {env for env, _ in coaching.CASES} == {"initial_A", "mid_A", "final_A"}


def test_audit_resume_checks_own_artifacts_and_does_not_repeat_complete_cases(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(coaching, "CASES", (("initial_A", 0), ("final_A", 1)))
    calls = []

    def run(environment, seed, **kwargs):
        calls.append((environment, seed))
        return result(environment, seed)

    monkeypatch.setattr(coaching, "diagnostic_episode", run)
    checks = []
    value = coaching.audit(store, lambda: checks.append(1))
    assert value["episodes"] == 2 and value["learning_samples"] == 0
    assert value["coach_correction"] is None
    assert len(checks) >= 3
    assert all("trace" not in row for row in value["rows"])
    assert len(list(tmp_path.rglob("*.json"))) == 2
    coaching.audit(store, lambda: None)
    assert len(calls) == 2
    path = tmp_path/value["artifacts"][0]["path"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="missing/changed"):
        coaching.audit(store, lambda: None)


def test_interruption_is_visible_and_failed_case_is_not_counted(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(coaching, "CASES", (("initial_A", 0),))

    def interrupted(*args, **kwargs):
        raise InterruptedError("user stop")

    monkeypatch.setattr(coaching, "diagnostic_episode", interrupted)
    with pytest.raises(InterruptedError):
        coaching.audit(store, lambda: None)
    assert not store.state["rows"]
    assert store.state["incomplete_attempts"][0]["reason"] == "InterruptedError: user stop"


def test_sealed_audit_store_is_never_mutated(tmp_path):
    store = Store(tmp_path)
    (tmp_path/"COMPLETED").touch()
    with pytest.raises(RuntimeError, match="immutable"):
        coaching.audit(store, lambda: None)
    assert store.state is None
