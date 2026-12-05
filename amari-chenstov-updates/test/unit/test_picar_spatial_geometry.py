"""Fix 9 CPU geometry, physical blockage, pairing and recovery contracts."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math

import numpy as np
import pytest

from numerical_experiment.picar_spatial_student import geometry
from src.robotics.actions import Calibration
from src.robotics.curriculum import direct_path_blocked
from src.robotics.simulator import PyBulletBackend, SimulatorConfig
from src.robotics.spatial_curriculum import (
    BLOCKING_MARGIN_M, CHASSIS_HALF_WIDTH_M, LAYOUT_VERSION, MIN_BLOCKING_WIDTH_M,
    OUTER_RADIUS_M, TARGET_RADIUS_M, all_straight_approaches_blocked, approach_envelope,
    barrier_intervals, difficulty, feasible_routes, sample_layout, straight_contact_margin,
    target_bearing, target_visible,
)


def config(**kwargs):
    return replace(geometry.simulator(), curriculum_exposure_override=None, **kwargs)


def mirrored(layout):
    return {**layout, **{k: (layout[k][0], -layout[k][1]) for k in ("start", "target", "obstacle")},
            "yaw": -layout["yaw"]}


def test_config_api_fixed_names_and_legacy_defaults():
    assert SimulatorConfig().layout_version == "legacy-v1"
    assert SimulatorConfig().width == 448
    cfg = geometry.simulator()
    assert (cfg.layout_version, cfg.width, cfg.height, cfg.domain_override) == (LAYOUT_VERSION, 320, 240, "A")
    assert cfg.control_interval_s == 1. and cfg.deadline_s == 20.
    assert cfg.calibration == Calibration()
    for fixed, d in (("initial_A", 0.), ("mid_A", .5), ("final_A", 1.)):
        cfg = geometry.simulator(44, 1024, fixed, 32, 24)
        assert sample_layout(0, 44, cfg)["curriculum"]["difficulty"] == d
        assert SimulatorConfig.from_dict(json.loads(json.dumps(asdict(cfg)))) == cfg
    with pytest.raises(ValueError):
        geometry.simulator(fixed="moderate_A")
    historical = asdict(SimulatorConfig())
    for name in ("layout_version", "curriculum_exposure_override", "domain_override", "staged_curriculum"):
        historical.pop(name)
    assert SimulatorConfig.from_dict(historical) == SimulatorConfig()


@pytest.mark.parametrize("exposure,expected", [(0, 0.), (128, 0.), (512, .5), (896, 1.), (1024, 1.), (1300, 1.)])
def test_observation_quintic_schedule(exposure, expected):
    assert difficulty(exposure) == pytest.approx(expected)
    assert difficulty(exposure * 2, 2048) == pytest.approx(expected)


@pytest.mark.parametrize("exposure,total", [(-1, 1024), (float("nan"), 1024), (True, 1024), (0, 0), (0, True)])
def test_schedule_rejects_invalid_clock(exposure, total):
    with pytest.raises(ValueError):
        difficulty(exposure, total)


def test_thousands_of_paired_layouts_keep_target_law_and_block_every_final_approach():
    audit = geometry.audit()
    assert audit["target_law_paired_constant"]
    assert audit["learning_samples"] == 0 and audit["diagnostic_only"]
    initial, final = audit["rows"][0], audit["rows"][-1]
    assert sum(r["accepted"] for r in audit["rows"]) == 9216
    assert initial["bearing_min_deg"] < -24. and initial["bearing_max_deg"] > 24.
    assert .15 < initial["bearing_within_5deg_fraction"] < .3
    assert .3 < initial["bearing_left_fraction"] < .5
    assert .3 < initial["bearing_right_fraction"] < .5
    assert .4 < initial["clear_fraction"] < .7
    assert initial["rejected"] > 0 and initial["rejection_counts"]
    assert final["all_straight_blocked_fraction"] == 1.
    assert final["clear_fraction"] == 0.
    assert final["min_physical_overlap_m"] >= BLOCKING_MARGIN_M
    assert final["barrier_variance_m2"] > .01
    assert final["min_conditional_endpoint_width_m"] >= MIN_BLOCKING_WIDTH_M
    for row in audit["rows"]:
        assert row["visible_fraction"] == row["feasible_fraction"] == 1.
        assert row["bearing_quantiles_deg"] == initial["bearing_quantiles_deg"]
        assert row["one_side_only_fraction"] > .5
    json.dumps(audit, allow_nan=False)


def test_same_seed_start_target_quantile_admission_and_named_streams_are_constant():
    cfg = config()
    for seed in range(128):
        initial = sample_layout(seed, 0., cfg)
        for exposure in (128., 256., 512., 768., 896., 1300.):
            layout = sample_layout(seed, exposure, cfg)
            for key in ("start", "target", "yaw", "mirror"):
                assert layout[key] == initial[key]
            for key in ("quantile", "proposals", "rejection_counts", "initial_interval_m", "blocking_interval_m"):
                assert layout["curriculum"][key] == initial["curriculum"][key]
            assert layout["curriculum"]["base_rng_stream"] != layout["curriculum"]["barrier_rng_stream"]
            assert feasible_routes(layout, cfg) and target_visible(layout, cfg)
            assert abs(target_bearing(layout)) <= math.radians(25)


def test_transport_continuity_connected_support_and_nonzero_conditional_variance():
    cfg = config()
    for seed in range(32):
        easy, hard = sample_layout(seed, 0., cfg), sample_layout(seed, 1024., cfg)
        y0, y1 = easy["obstacle"][1], hard["obstacle"][1]
        for exposure in np.linspace(0, 1024, 65):
            layout = sample_layout(seed, float(exposure), cfg)
            assert layout["obstacle"][1] == pytest.approx((1 - difficulty(exposure)) * y0 + difficulty(exposure) * y1)
            assert cfg.barrier_bounds[0] <= layout["obstacle"][1] <= cfg.barrier_bounds[1]
            assert feasible_routes(layout, cfg)
        for endpoint in (128., 896.):
            before, after = [sample_layout(seed, endpoint + offset, cfg)["obstacle"][1] for offset in (-.01, .01)]
            assert abs(before - after) < 1e-10
        interval = hard["curriculum"]["blocking_interval_m"]
        # This is variance conditional on a fixed start/target, not variance
        # manufactured by different targets having deterministic final barriers.
        assert (interval[1] - interval[0]) ** 2 / 12 > .0005
        for y in interval:
            assert all_straight_approaches_blocked({**hard, "obstacle": (1.575, y)})


def test_physical_uninflated_chassis_sat_blocks_every_contact_heading_including_edges():
    cfg = config()
    for seed in range(96):
        layout = sample_layout(seed, 1024, cfg)
        sx, sy = layout["start"]
        tx, ty = layout["target"]
        angle = math.atan2(ty - sy, tx - sx)
        cone = math.asin((OUTER_RADIUS_M + TARGET_RADIUS_M) / math.hypot(tx - sx, ty - sy))
        # Independent physical OBB/AABB SAT, no clearance-expanded helper.
        for yaw in np.linspace(angle - cone, angle + cone, 41):
            c, s = math.cos(yaw), math.sin(yaw)
            x, y = 1.575, sy + (1.575 - sx) * math.tan(yaw)
            dx, dy = x - 1.575, y - layout["obstacle"][1]
            overlaps = []
            for ax, ay in ((1., 0.), (0., 1.), (c, s), (-s, c)):
                physical_chassis = .16 * abs(ax * c + ay * s) + .067 * abs(-ax * s + ay * c)
                physical_barrier = .125 * abs(ax) + .25 * abs(ay)
                overlaps.append(physical_chassis + physical_barrier - abs(ax * dx + ay * dy))
            assert min(overlaps) >= BLOCKING_MARGIN_M


def test_inflated_centerline_is_not_an_all_contact_approach_certificate():
    layout = {"start": (.5, 0.), "target": (2.9, 0.), "yaw": 0., "obstacle": (1.575, .34)}
    assert direct_path_blocked(layout)
    assert not all_straight_approaches_blocked(layout)
    # A downward heading can still touch the ball at its edge, while the
    # physical chassis and wheels pass entirely below this barrier.
    yaw = -math.asin((CHASSIS_HALF_WIDTH_M + TARGET_RADIUS_M - .001) / 2.4)
    at_front_edge = (1.45 - .5) * math.tan(yaw)
    upper_vehicle = at_front_edge + .16 * abs(math.sin(yaw)) + .09 * math.cos(yaw)
    assert upper_vehicle < .34 - .25


def test_mirror_equivariance_of_certificates_routes_and_intervals():
    cfg = config()
    for seed in range(128):
        layout = sample_layout(seed, 512, cfg)
        other = mirrored(layout)
        assert target_bearing(other) == pytest.approx(-target_bearing(layout))
        assert straight_contact_margin(other) == pytest.approx(straight_contact_margin(layout))
        a, b = approach_envelope(layout)
        assert approach_envelope(other) == pytest.approx((-b, -a))
        assert target_visible(other, cfg) == target_visible(layout, cfg)
        assert set(feasible_routes(other, cfg)) == {"right" if s == "left" else "left" for s in feasible_routes(layout, cfg)}
        initial, final = barrier_intervals(layout, cfg)
        oi, of = barrier_intervals(other, cfg)
        assert oi == pytest.approx((-initial[1], -initial[0]))
        assert of == pytest.approx((-final[1], -final[0]))


def test_asymmetric_configured_bounds_are_preserved_after_mirroring():
    cfg = config(barrier_bounds=(-.8, .9))
    for seed in range(128):
        for exposure in (0, 512, 1024):
            layout = sample_layout(seed, exposure, cfg)
            assert -.8 <= layout["obstacle"][1] <= .9
            assert layout["curriculum"]["initial_interval_m"] == [-.8, .9]


def test_weak_steering_fails_promptly_without_difficulty_dependent_retries():
    cfg = config(calibration=Calibration(steering_limit_rad=math.radians(10)))
    with pytest.raises(ValueError, match="connected feasible"):
        sample_layout(0, 0, cfg)
    with pytest.raises(ValueError, match="connected feasible"):
        sample_layout(0, 1024, cfg)


def test_additive_bullet_dispatch_and_json_snapshot_resume_config():
    pytest.importorskip("pybullet")
    cfg = replace(geometry.simulator(1300, 1024, None, 32, 24), realtime=False)
    with PyBulletBackend(cfg, run_id="fix9-resume-unit") as sim:
        sim.reset(seed=5, exposure_intervals=1300)
        layout = deepcopy(sim.diagnostics()["layout"])
        sim.advance(12, training=False, capture=False)
        assert sim.diagnostics()["layout"] == layout  # No in-episode teleport.
        snapshot = json.loads(json.dumps(sim.snapshot()))
        with PyBulletBackend.from_snapshot(snapshot) as restored:
            assert restored.config == cfg
            assert json.dumps(restored.diagnostics()["layout"], sort_keys=True) == json.dumps(layout, sort_keys=True)
            assert layout["curriculum"]["reset_exposure_intervals"] == 1300
            assert layout["curriculum"]["difficulty"] == 1.
            for backend in (sim, restored):
                backend.advance(12, training=False, capture=False)
            assert restored.diagnostics()["position_m"] == sim.diagnostics()["position_m"]


class MemoryStore:
    def __init__(self, root=None):
        self.root = root
        self.saved, self.writes = None, 0

    def load_checkpoint(self, **kwargs):
        return deepcopy(self.saved)

    def checkpoint(self, state, **kwargs):
        self.saved = json.loads(json.dumps(state))
        self.writes += 1


def test_resumable_audit_keeps_committed_rows_and_rejects_incompatible_config(monkeypatch, tmp_path):
    from PIL import Image

    store, calls = MemoryStore(tmp_path), []

    def episode(environment, seed):
        calls.append((environment, seed))
        return {"environment": environment, "layout_seed": seed, "success": True, "collision": False}

    monkeypatch.setattr(geometry, "diagnostic_episode", episode)

    def interrupt():
        if store.writes == len(geometry.AUDIT_FRACTIONS) + 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        geometry.geometry_audit(store, interrupt)
    assert len(store.saved["rows"]) == 2
    def interrupt_example():
        if len(store.saved["examples"]) == 1:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        geometry.geometry_audit(store, interrupt_example)
    first_path = tmp_path / store.saved["examples"][0]["path"]
    mtime = first_path.stat().st_mtime_ns
    result = geometry.geometry_audit(store, lambda: None)
    assert calls == list(geometry.PHYSICS_CASES)
    assert result["layout"]["target_law_paired_constant"]
    assert result["physics_successes"] == len(geometry.PHYSICS_CASES)
    assert len(result["examples"]) == 3
    assert first_path.stat().st_mtime_ns == mtime
    for example in result["examples"]:
        assert example["layout_seed"] == 4
        with Image.open(tmp_path / example["path"]) as image:
            rgb = np.asarray(image)
            assert image.size == (640, 480) and rgb.std() > 20
            # The actual ball and chassis must be present, not a blank render.
            assert ((rgb[..., 0] > 150) & (rgb[..., 1] < 70)).any()
            assert ((rgb[..., 1] > 120) & (rgb[..., 0] < 80)).any()
    writes = store.writes
    assert geometry.geometry_audit(store, lambda: None) == result
    assert store.writes == writes
    first_path.unlink()
    with pytest.raises(ValueError, match="committed geometry example"):
        geometry.geometry_audit(store, lambda: None)
    store.saved["examples"] = []
    store.saved["identity"]["config"]["width"] = 448
    with pytest.raises(ValueError, match="incompatible"):
        geometry.geometry_audit(store, lambda: None)


@pytest.mark.parametrize("environment,seed", [("initial_A", 0), ("final_A", 0)])
def test_tiny_actual_delayed_timely_coach_physics(environment, seed):
    pytest.importorskip("pybullet")
    result = geometry.diagnostic_episode(environment, seed)
    assert result["success"] and not result["collision"], result
    assert result["elapsed_s"] <= 20.
    assert result["learning_samples"] == 0 and result["diagnostic_only"]
    assert result["trace"][0]["executed_controls"]["drive_mps"] == 0.
