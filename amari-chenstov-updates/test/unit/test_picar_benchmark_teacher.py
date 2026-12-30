from dataclasses import replace
import math

import pytest

from numerical_experiment.picar_benchmark import teacher
from src.robotics.protocol import Control, RobotObservation
from src.seeding import derive_component_seed


SIZE = (32, 24)
CAMPAIGN_PASSAGE_SEED = derive_component_seed(24002612, "plan24:layout:training:passage:1")


@pytest.fixture
def bullet():
    pytest.importorskip("numpy")
    return pytest.importorskip("pybullet")


def test_layout_proposals_are_deterministic_paired_and_screened():
    cfg = teacher.config("passage")
    assert (cfg.width, cfg.height, cfg.control_interval_s, cfg.deadline_s) == (128, 96, 1., 30.)
    assert teacher.config("stopping") == teacher.config("stop")
    for task in ("stop", "passage"):
        nominal = teacher.layout(0, task)
        reflected = teacher.layout(0, task, mirrored=True)
        assert reflected == nominal.reflected()
        assert reflected.reflected() == teacher.layout(0, task)
        assert nominal != teacher.layout(0, task, family=1)
        assert nominal.target != teacher.layout(1, task).target
        assert not teacher.geometry_rejections(nominal)
        assert not teacher.geometry_rejections(reflected)

    scene = teacher.layout(0, "passage")
    open_direct = replace(scene, obstacle=(scene.obstacle[0], .95))
    report = teacher.admission_report([teacher.admit_layout(open_direct)])
    assert report["scope"] == "nominal_layouts_only"
    assert report["proposed_pairs"] == 1
    assert report["admitted_pairs"] == 0
    assert report["rejection_rate"] == 1.
    assert report["rejection_counts"] == {"mirror=1:direct_path_open": 1, "mirror=-1:direct_path_open": 1}
    assert not report["demonstrations"]
    one_side = replace(scene, obstacle=(scene.obstacle[0], .82), target=(3.2, .83),
                       start=(.38, .80), yaw=0.)
    assert "no_kinematic_path:left" in teacher.geometry_rejections(one_side)

    stop = teacher.layout(0, "stop")
    no_runup = replace(stop, target=(stop.start[0] + .95, stop.start[1]))
    assert teacher.geometry_rejections(no_runup) == ("insufficient_braking_approach",)


def test_common_outcome_and_private_scoring_are_separate():
    far = teacher.Measurements("stop", 10., .60, .015, .01, 2., "far", None)
    assert teacher.common_outcome(far).complete
    assert teacher.private_score(far, "far").success
    assert teacher.private_score(far, "near").reason == "wrong_convention"
    assert not teacher.common_outcome(replace(far, speed_mps=.06)).complete
    assert not teacher.common_outcome(replace(far, dwell_s=1.99)).complete
    assert not teacher.common_outcome(replace(far, clearance_m=.41)).complete
    assert not teacher.common_outcome(replace(far, heading_error_rad=.30)).complete
    assert teacher.private_score(replace(far, target_contact=True), "far").reason == "contact"
    assert teacher.private_score(replace(far, timed_out=True), "far").reason == "deadline"
    assert teacher.private_score(far, "far", rescued=True).reason == "rescue"

    found = replace(far, task="passage", settled_band="arrival", first_gate="left")
    assert teacher.common_outcome(found).complete
    assert teacher.private_score(found, "right").reason == "wrong_convention"
    assert not teacher.common_outcome(replace(found, first_gate=None)).complete


def test_controls_round_trip_through_calibrated_legacy_action_hull():
    cal = teacher.config("stop").calibration
    for steering, speed in ((0., 0.), (.1, .1), (-.2, .1), (0., -.05), (.4, .2)):
        control = replace(cal.neutral(), steering_rad=steering, drive_mps=speed)
        weights = teacher.action_weights(control, cal)
        assert len(weights) == 8 and min(weights) >= 0.
        assert sum(weights) == pytest.approx(1.)
        rebuilt = cal.map_distribution(weights)
        assert rebuilt.steering_rad == pytest.approx(steering)
        assert rebuilt.drive_mps == pytest.approx(speed)
        assert rebuilt.tilt_rad == cal.tilt_neutral_rad and rebuilt.pan_rad == 0.
    with pytest.raises(ValueError, match="turn weight"):
        teacher.action_weights(Control(steering_rad=.41, drive_mps=.10), cal)
    with pytest.raises(ValueError, match="camera is fixed"):
        teacher.action_weights(Control(pan_rad=.1), cal)


@pytest.mark.parametrize("task,seed", [("passage", CAMPAIGN_PASSAGE_SEED), ("stop", 0)])
def test_nominal_admission_requires_four_measured_demonstrations(bullet, task, seed):
    admission = teacher.admit_layout(teacher.layout(seed, task), size=SIZE)
    assert admission.admitted, (admission.rejections, admission.demonstrations)
    assert {(row["mirror"], row["choice"]) for row in admission.demonstrations} == {
        (mirror, choice) for mirror in (-1, 1) for choice in teacher.CONVENTIONS[task]
    }
    for row in admission.demonstrations:
        assert row["success"] and row["common_complete"]
        assert row["dwell_s"] >= teacher.DWELL_S
        assert row["speed_mps"] <= .02 and abs(row["heading_error_rad"]) <= math.radians(15)
        assert not row["target_contact"] and not row["unsafe_contact"]
        assert row["elapsed_s"] < 30.
        if task == "passage":
            assert row["first_gate"] == row["choice"]
            assert row["minimum_gate_clearance_m"] > 0.
        else:
            low, high = teacher.STOP_BANDS[row["choice"]]
            assert low <= row["clearance_m"] <= high
    report = teacher.admission_report([admission])
    assert report["admitted_pairs"] == 1 and len(report["accepted_layouts"]) == 1
    assert len(report["demonstrations"]) == 4


def test_policy_boundary_and_replay_use_only_causal_observations_and_controls(bullet, monkeypatch):
    seed = 0
    reference, demonstration = teacher.episode("stop", seed, "far")
    assert reference["success"] and len(demonstration) == reference["intervals"]
    calls = []

    def student(observed, instruction):
        expected, control = demonstration[len(calls)]
        assert type(observed) is RobotObservation
        assert instruction == teacher.INSTRUCTIONS["far"]
        assert (observed.width, observed.height) == (128, 96)
        assert observed.rgb == expected.rgb
        assert observed.run_id == "benchmark"
        assert not any(hasattr(observed, key) for key in ("layout", "seed", "pose", "choice", "first_gate"))
        assert observed.executed_controls == (calls[-1][1] if calls else Control())
        calls.append((observed, control))
        return control

    def teacher_forbidden(*args):
        pytest.fail("external policy path consulted privileged teacher")

    monkeypatch.setattr(teacher, "command", teacher_forbidden)
    replay, pairs = teacher.episode("stop", seed, "far", policy=student)
    assert replay == reference
    assert pairs == calls


def test_bullet_collision_fails_before_the_command_boundary(bullet):
    def straight(observed, instruction):
        return Control(drive_mps=.20)

    summary, pairs = teacher.episode("passage", 0, "left", size=SIZE, policy=straight)
    assert not summary["success"] and not summary["common_complete"]
    assert summary["reason"] == "contact" and summary["unsafe_contact"]
    assert summary["first_gate"] is None
    assert 0. < summary["elapsed_s"] < len(pairs) == summary["intervals"]

    scene = teacher.layout(0, "stop")
    bearing = math.atan2(scene.target[1] - scene.start[1], scene.target[0] - scene.start[0])
    summary, _ = teacher.episode("stop", 0, "near", size=SIZE, policy=straight,
                                 perturbation=(0., 0., bearing - scene.yaw))
    assert not summary["success"] and summary["target_contact"]
    assert summary["reason"] == "contact" and summary["dwell_s"] == 0.


def test_bullet_replans_after_deviation_and_keeps_perturbations_separate(bullet):
    with teacher.environment("stop", teacher.layout(0, "stop"), size=SIZE) as sim:
        sim.reset(seed=0)
        state = sim.teacher_state()
        teacher.command(state, "near")
        original = state.waypoints
        for _ in range(2):
            sim.step(Control(steering_rad=.23, drive_mps=.2), training=False)
        for _ in range(20):
            if teacher.common_outcome(sim.measurements()).complete:
                break
            sim.step(teacher.command(sim.teacher_state(), "near"), training=False)
        assert state.replans == 1 and state.waypoints != original
        assert teacher.private_score(sim.measurements(), "near").success

    panel = teacher.perturbation_panel(teacher.layout(7, "passage"), size=SIZE,
                                       offsets=((.04, .06, .10),))
    assert {row["choice"] for row in panel} == {"left", "right"}
    assert all(row["scope"] == "perturbation_only" and row["success"] for row in panel)
