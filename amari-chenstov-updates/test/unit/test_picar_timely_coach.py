"""Deterministic CPU geometry diagnostics, never learning or model inference."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math

import pytest

from numerical_experiment.picar_coaching.coach import GeometricCoach, bicycle_step
from numerical_experiment.picar_timely_coaching.coach import TimelyCoachConfig, TimelyGeometricCoach
from src.robotics.actions import Calibration
from src.robotics.geometry import target_geometry
from src.robotics.protocol import Control, RobotCommand
from src.robotics.simulator import SimulatorConfig


CFG = SimulatorConfig(realtime=False, width=16, height=12, control_interval_s=1.,
                      deadline_s=25., task_version="ball-contact-v1", domain_override="A")
OPEN = replace(CFG, obstacle_enabled=False)


def diagnostic(*, position=(.5, 0.), yaw=0., target=(2.9, 0.), obstacle=(1.575, 0.),
               now=0., controls=Control(), speed=None):
    return {"position_m": (*position, .045),
            "orientation_xyzw": (0., 0., math.sin(yaw/2), math.cos(yaw/2)),
            "layout": {"start": (.5, 0.), "target": target, "obstacle": obstacle},
            "steering_gain": 1., "simulator_time_s": now,
            "geometry": {"speed_mps": abs(controls.drive_mps) if speed is None else speed,
                         "clearance_m": 2.}, "executed_controls": asdict(controls)}


def stable(proposal):
    proposal = deepcopy(proposal)
    proposal["diagnostics"].pop("planning_elapsed_s", None)
    return proposal


def test_base_proposal_shape_and_geometry_is_private_not_in_text():
    coach = TimelyGeometricCoach()
    assert isinstance(coach, GeometricCoach)
    result = coach.propose(diagnostic(), CFG)
    assert set(result) == {"text", "reason", "maneuver", "safety", "diagnostics"}
    assert result["text"].startswith("For the next action, ")
    assert type(result["safety"]) is bool
    assert result["diagnostics"]["privileged"]
    assert not any(c.isdigit() for c in result["text"])
    assert not any(word in result["text"] for word in ("coordinates", "radius", "latency", "waypoint"))


@pytest.mark.parametrize("side", [-1, 1])
def test_approach_miss_below_old_angular_threshold_gets_early_turn(side):
    coach = TimelyGeometricCoach()
    d = diagnostic(target=(2.9, side*.4))
    proposal = coach.propose(d, OPEN)
    assert abs(proposal["diagnostics"]["target_heading_error_rad"]) < math.radians(12)
    intercept = proposal["diagnostics"]["projected_intercept"]
    assert not intercept["straight_intercepts"]
    assert intercept["miss_distance_m"] > intercept["target_radius_m"]
    assert proposal["maneuver"] == ("steer_left" if side == 1 else "steer_right")
    assert proposal["diagnostics"]["planned_controls"]["steering_rad"]*side < 0


def test_straight_intercept_uses_shared_contact_geometry_not_camera_or_success_disk():
    coach = TimelyGeometricCoach()
    p = coach.propose(diagnostic(controls=Control(pan_rad=.8)), OPEN)
    hit = p["diagnostics"]["projected_intercept"]
    radius = -target_geometry((0., 0.), 0., 0., (.16, 0.), False).clearance_m
    assert hit["target_radius_m"] == radius
    assert hit["contact_half_width_m"] == pytest.approx(coach.geometry.chassis_half_width_m+radius)
    assert hit["straight_intercepts"]
    assert not p["diagnostics"]["camera_pan_used_for_alignment"]
    assert p["maneuver"] == "forward"
    # Chassis contact includes a front corner, not just bumper center distance.
    assert coach._contact((2.7, 0., 0.), (2.9, .09))["contact"]
    assert not coach._contact((2.7, 0., 0.), (2.9, .3))["contact"]


def test_full_pipeline_latency_and_action_hold_are_distinct():
    coach = TimelyGeometricCoach()
    current = Control(drive_mps=.2, steering_rad=-CFG.calibration.steering_limit_rad)
    d = diagnostic(position=(1.2, 0.), yaw=-.2, controls=current)
    d.update(inference_duration_s=.5, capture_to_command_s=.95)
    p = coach.propose(d, OPEN)
    audit = p["diagnostics"]
    expected = bicycle_step((1.2, 0., -.2), current, 1., steering_gain=1.)
    assert audit["latency_s"] == 1.
    assert audit["latency_uncertainty_s"] == .12
    assert audit["action_duration_s"] == 1.
    assert audit["predicted_command_pose"] == pytest.approx(expected)
    assert audit["sweeps"][audit["plan"][0]]["horizon_s"] == 1.
    d["capture_to_command_s"] = 1.3
    assert coach.propose(d, OPEN)["diagnostics"]["latency_s"] == 1.3


def test_command_expiry_brakes_instead_of_assuming_full_latency_motion():
    coach = TimelyGeometricCoach()
    d = diagnostic(now=10., controls=Control(drive_mps=.2))
    d["execution_deadline_s"] = 10.2
    p = coach.propose(d, OPEN)
    # .2 s powered + .4 s linearly braking: .04 + .04 m.
    assert p["diagnostics"]["predicted_command_pose"][:2] == pytest.approx((.58, 0.))


def test_steering_is_straightened_when_delayed_turn_would_overshoot():
    coach = TimelyGeometricCoach()
    current = Control(drive_mps=.2, steering_rad=-CFG.calibration.steering_limit_rad)
    # Old control will finish aligning during the capture-to-command delay.
    rate = .2*math.tan(CFG.calibration.steering_limit_rad)/.2
    p = coach.propose(diagnostic(yaw=-rate, controls=current), OPEN)
    assert p["maneuver"] == "forward"
    assert p["diagnostics"]["planned_controls"]["steering_rad"] == 0.
    assert "straighten" in p["text"]


@pytest.mark.parametrize("side", [-1, 1])
def test_passed_waypoint_is_not_a_backward_steering_target(side):
    coach = TimelyGeometricCoach()
    first = coach.propose(diagnostic(obstacle=(1.575, -side*.2)), CFG)
    assert first["diagnostics"]["route_side"] == side
    p = coach.propose(diagnostic(now=4., position=(1.25, side*.36),
                                 obstacle=(1.575, -side*.2)), CFG)
    assert p["diagnostics"]["route_stage"] == 1
    assert p["diagnostics"]["aim_m"][0] > 1.25
    assert p["diagnostics"]["route_side"] == side
    assert p["maneuver"] != "stop"


def test_route_retained_until_full_vehicle_passes_then_target_pursuit():
    coach = TimelyGeometricCoach()
    coach.propose(diagnostic(), CFG)
    p = coach.propose(diagnostic(now=8., position=(1.75, .55)), CFG)
    assert p["diagnostics"]["route_side"] == 1
    assert not p["diagnostics"]["full_footprint_passed_barrier"]
    p = coach.propose(diagnostic(now=9., position=(2.05, .55)), CFG)
    assert p["diagnostics"]["route_side"] is None
    assert p["diagnostics"]["full_footprint_passed_barrier"]


def test_route_can_replan_after_unguided_motion_makes_committed_side_unreachable():
    coach = TimelyGeometricCoach()
    assert coach.propose(diagnostic(), CFG)["diagnostics"]["route_side"] == 1
    # Reaching the other passage must not induce a turn across the barrier.
    p = coach.propose(diagnostic(now=5., position=(1.25, -.55)), CFG)
    assert p["diagnostics"]["route_side"] == -1
    assert p["maneuver"] == "pass_right_straight"
    assert p["diagnostics"]["aim_m"][0] > 1.25


def test_wall_reverse_requires_rear_clearance_and_stopping_before_direction_change():
    coach = TimelyGeometricCoach()
    p = coach.propose(diagnostic(position=(3.28, 0.)), OPEN)
    assert p["maneuver"] == "reverse" and p["safety"]
    assert p["diagnostics"]["planned_controls"]["drive_mps"] < 0
    assert p["diagnostics"]["sweeps"]["reverse"]["safe"]
    moving = diagnostic(position=(3.25, 0.), controls=Control(drive_mps=.2))
    p = TimelyGeometricCoach().propose(moving, OPEN)
    assert p["maneuver"] == "stop" and p["safety"]
    # No command can undo motion which hits a wall before it arrives.
    assert not p["diagnostics"]["latency_sweep"]["safe"]


def test_action_candidates_are_actual_calibrated_probability_mixtures():
    calibration = Calibration(steering_limit_rad=.3, forward_limit_mps=.15, reverse_limit_mps=.08)
    cfg = replace(OPEN, calibration=calibration, control_interval_s=.5)
    p = TimelyGeometricCoach().propose(diagnostic(target=(2.9, .4)), cfg)
    planned = Control(**p["diagnostics"]["planned_controls"])
    calibration.validate(planned)
    assert planned.drive_mps == .15
    assert p["diagnostics"]["action_duration_s"] == .5
    assert p["diagnostics"]["lookahead_actions"] <= 3
    assert len(p["diagnostics"]["plan"]) <= 3


def test_all_candidates_are_teacher_executable_categorical_actions():
    coach = TimelyGeometricCoach()
    actions = coach._actions(CFG)
    assert set(actions) == {"forward", "left", "right", "stop", "reverse"}
    for name, index in {"forward": 2, "left": 0, "right": 1, "stop": 7, "reverse": 3}.items():
        expected = CFG.calibration.map_distribution([float(i == index) for i in range(8)])
        assert actions[name] == expected
    for d in (diagnostic(target=(2.9, .4)), diagnostic(target=(2.9, -.4)), diagnostic()):
        p = coach.propose(d, CFG)
        assert "gently" not in p["text"] and "slightly" not in p["text"]
        maneuver = p["maneuver"]
        name = "left" if maneuver.endswith("left") else "right" if maneuver.endswith("right") else "forward"
        assert Control(**p["diagnostics"]["planned_controls"]) == actions[name]


def test_robust_intercept_prefers_forward_even_after_recent_corrective_turn():
    coach = TimelyGeometricCoach()
    coach.propose(diagnostic(target=(2.9, .4)), OPEN)
    p = coach.propose(diagnostic(now=1.), OPEN)
    assert p["reason"] == "robust_straight_intercept"
    assert p["diagnostics"]["straight_corridor_clear"]
    assert p["maneuver"] == "forward"
    assert p["diagnostics"]["plan"] == ["forward"]


def test_intercept_does_not_authorize_forward_through_barrier():
    p = TimelyGeometricCoach().propose(diagnostic(), CFG)
    assert p["diagnostics"]["projected_intercept"]["straight_intercepts"]
    assert not p["diagnostics"]["straight_corridor_clear"]
    assert p["maneuver"].startswith("pass_") and p["maneuver"] != "pass_left_straight"


@pytest.mark.parametrize("mutation", [
    {"steering_gain": math.nan}, {"orientation_xyzw": (0., 0., 0., 0.)},
    {"position_m": (math.nan, 0.)}, {"capture_to_command_s": 3.},
    {"executed_controls": {"drive_mps": 5.}},
])
def test_unreliable_geometry_or_unbounded_latency_abstains(mutation):
    d = diagnostic()
    d.update(mutation)
    assert TimelyGeometricCoach().propose(d, OPEN)["text"] is None


def test_moving_first_pose_without_controls_abstains_but_history_can_estimate_motion():
    coach = TimelyGeometricCoach()
    first = diagnostic()
    first.pop("executed_controls")
    coach.propose(first, OPEN)
    second = diagnostic(now=1., position=(.7, 0.), speed=.2)
    second.pop("executed_controls")
    assert coach.propose(second, OPEN)["text"] is not None
    moving = TimelyGeometricCoach()
    assert moving.propose(second, OPEN)["text"] is None
    third = diagnostic(now=2., position=(.9, 0.), speed=.2)
    third.pop("executed_controls")
    assert moving.propose(third, OPEN)["text"] is not None


def test_snapshots_resume_json_exact_decisions_and_do_not_alias():
    coach = TimelyGeometricCoach()
    coach.propose(diagnostic(), CFG)
    snapshot = json.loads(json.dumps(coach.state_dict(), allow_nan=False))
    resumed = TimelyGeometricCoach()
    resumed.load_state_dict(snapshot)
    snapshot["state"]["route_side"] = -1
    assert resumed.state_dict()["state"]["route_side"] == 1
    for now, position in ((1., (.7, .1)), (4., (1.25, .5)), (8., (2., .55))):
        d = diagnostic(now=now, position=position)
        assert stable(coach.propose(d, CFG)) == stable(resumed.propose(d, CFG))
        assert coach.state_dict() == resumed.state_dict()
    incompatible = TimelyGeometricCoach(TimelyCoachConfig(lookahead_actions=2))
    with pytest.raises(ValueError, match="incompatible"):
        incompatible.load_state_dict(coach.state_dict())
    with pytest.raises(ValueError, match="incompatible"):
        resumed.load_state_dict(GeometricCoach().state_dict())


def test_reset_on_episode_clock_or_layout_change_discards_route():
    coach = TimelyGeometricCoach()
    coach.propose(diagnostic(now=5.), CFG)
    coach.propose(diagnostic(now=6., position=(1.3, .55)), CFG)
    assert coach.state_dict()["state"]["route_progress_m"] > .5
    reset = coach.propose(diagnostic(now=0.), CFG)
    fresh = TimelyGeometricCoach().propose(diagnostic(), CFG)
    assert stable(reset) == stable(fresh)


@pytest.mark.parametrize("kwargs", [{"lookahead_actions": 4}, {"beam_width": 17},
                                      {"latency_uncertainty_s": .5}, {"control_latency_s": 0.}])
def test_bounded_configuration_rejects_unsupported_search(kwargs):
    with pytest.raises(ValueError):
        TimelyCoachConfig(**kwargs)


def kinematic_episode(*, target_y=0., obstacle_y=0., obstacle=True):
    """One decision/s; its command arrives one second later, not immediately."""
    coach, pose, current = TimelyGeometricCoach(), (.5, 0., 0.), Control()
    cfg = CFG if obstacle else OPEN
    maneuvers = []
    for decision in range(25):
        d = diagnostic(now=float(decision), position=pose[:2], yaw=pose[2],
                       target=(2.9, target_y), obstacle=(1.575, obstacle_y), controls=current)
        p = coach.propose(d, cfg)
        maneuvers.append(p["maneuver"])
        actual = coach._trace(pose, current, 1., d, cfg)
        assert actual["safe"], (decision, p, pose)
        pose = tuple(actual["end_pose"])
        if actual["contact"]:
            return maneuvers
        current = Control(**p["diagnostics"].get("planned_controls", asdict(Control())))
    pytest.fail(f"No contact after delayed trajectory: {pose}, {maneuvers}")


@pytest.mark.parametrize("target_y", [-.4, 0., .4])
def test_delayed_action_cadence_reaches_offset_target_and_straightens(target_y):
    maneuvers = kinematic_episode(target_y=target_y, obstacle=False)
    assert "forward" in maneuvers
    if target_y:
        assert maneuvers[0] == ("steer_left" if target_y > 0 else "steer_right")
        assert "stop" not in maneuvers


@pytest.mark.parametrize("obstacle_y", [-.2, 0., .2])
def test_delayed_action_cadence_negotiates_barrier_without_chronic_stops(obstacle_y):
    maneuvers = kinematic_episode(obstacle_y=obstacle_y)
    assert maneuvers[0].startswith("pass_")
    assert "forward" in maneuvers
    assert maneuvers.count("stop") <= 1


def bullet_diagnostic_episode(*, target_y=0., obstacle_y=0., obstacle=True, teacher_floor=0.):
    """Tiny CPU-only direct execution; no demonstration/replay/Fisher evidence."""
    pytest.importorskip("pybullet")
    from src.robotics.simulator import PyBulletBackend

    cfg = CFG if obstacle else OPEN
    sim = PyBulletBackend(cfg, run_id="fix8-geometry-unit-diagnostic")
    coach, maneuvers = TimelyGeometricCoach(), []
    try:
        sim.reset(seed=4)
        p, cid = sim._p, sim.client_id
        sim._layout.update(start=(.5, 0.), target=(2.9, target_y), obstacle=(1.575, obstacle_y), yaw=0.)
        p.resetBasePositionAndOrientation(sim.vehicle_id, (.5, 0., .045), (0., 0., 0., 1.), physicsClientId=cid)
        p.resetBaseVelocity(sim.vehicle_id, (0., 0., 0.), (0., 0., 0.), physicsClientId=cid)
        p.resetBasePositionAndOrientation(sim.target_id, (2.9, target_y, .1), (0., 0., 0., 1.), physicsClientId=cid)
        if obstacle:
            p.resetBasePositionAndOrientation(sim.obstacle_id, (1.575, obstacle_y, .045),
                                              (0., 0., 0., 1.), physicsClientId=cid)
        p.performCollisionDetection(physicsClientId=cid)
        for decision in range(25):
            d = sim.diagnostics()
            d["executed_controls"] = asdict(sim.observe().executed_controls)
            proposal = coach.propose(d, cfg)
            maneuvers.append(proposal["maneuver"])
            # Pending command cannot affect the vehicle for the full next second.
            sim.advance(round(1./cfg.physics_dt_s), training=False, capture=False)
            if sim.diagnostics()["end_reason"]:
                break
            observation = sim.observe()
            control = Control(**proposal["diagnostics"].get("planned_controls", asdict(Control())))
            if teacher_floor:
                maneuver = proposal["maneuver"] or "stop"
                index = (7 if maneuver == "stop" else 3 if maneuver == "reverse" else
                         0 if maneuver.endswith("left") else 1 if maneuver.endswith("right") else 2)
                probabilities = [teacher_floor]*8
                probabilities[index] = 1.-7*teacher_floor
                control = cfg.calibration.map_distribution(probabilities)
            command = RobotCommand(sim.run_id, sim.session_id, decision, observation.observation_id,
                                   control, sim.time_s, 1., sim.time_s+1.)
            receipt = sim.command(command)
            assert receipt.accepted and receipt.executed_controls == control
        assert sim.exposure_intervals == 0.
        return sim.diagnostics(), maneuvers
    finally:
        sim.close()


@pytest.mark.parametrize("target_y,obstacle_y,obstacle", [(.4, 0., False), (-.4, 0., False),
                                                          (0., -.2, True), (0., .2, True)])
def test_tiny_bullet_delayed_diagnostic_rollout(target_y, obstacle_y, obstacle):
    final, maneuvers = bullet_diagnostic_episode(target_y=target_y, obstacle_y=obstacle_y, obstacle=obstacle)
    assert not final["unsafe_contact"], (final, maneuvers)
    assert final["end_reason"] == "success", (final, maneuvers)
    assert "forward" in maneuvers


def test_tiny_bullet_rollout_with_actual_teacher_probability_floor():
    final, maneuvers = bullet_diagnostic_episode(target_y=.4, obstacle=False, teacher_floor=.001)
    assert final["end_reason"] == "success", (final, maneuvers)
    assert not final["unsafe_contact"]
    assert "steer_left" in maneuvers and "forward" in maneuvers
