from dataclasses import replace
import math

import pytest

from numerical_experiment.picar_creativity.environment import (
    CreativityBackend, CreativityWorker, coaching_probability, episode_geometry, exploration_scale,
    layout_difficulty, simulator_config,
)
from src.robotics.protocol import RobotCommand
from src.robotics.simulator import SimulatorConfig
from src.robotics.spatial_curriculum import sample_layout


DT = 1 / 240


def config(*, fixed=None, deadline=20., period=1., realtime=False):
    return simulator_config(fixed=fixed, base=SimulatorConfig(
        physics_dt_s=DT, deadline_s=deadline, control_interval_s=period,
        width=32, height=24, realtime=realtime))


def script_contacts(monkeypatch, sim, contacts):
    monkeypatch.setattr(sim, "_physics_contacts", lambda: contacts.get(sim._ticks, (False, False)))


def raw_bonus(result):
    bonus = result.reward_components.terminal_bonus
    return bonus * abs(bonus)


def drive(sim, speed):
    return replace(sim.config.calibration.neutral(), drive_mps=speed)


def test_curriculum_smooth_boundaries_and_exact_midpoint_gate_counts():
    assert [layout_difficulty(n) for n in (0, 512, 1024, 1536, 2048)] == [0, 0, .5, 1, 1]
    assert [exploration_scale(n) for n in (0, 512, 1024, 1536, 1792, 2048)] == [1, 1, .625, .25, .125, 0]
    assert [coaching_probability(n) for n in (0, 255.5, 511.5, 1535.5, 2048)] == [.5, .5, .125, 0, 0]
    counts = [math.fsum(coaching_probability(n) for n in range(start, end))
              for start, end in ((0, 256), (256, 512), (512, 1536), (1536, 2048))]
    assert counts == pytest.approx([128, 80, 64, 0])
    for curve, knots in ((layout_difficulty, (512, 1536)), (coaching_probability, (255.5, 511.5, 1535.5)),
                         (exploration_scale, (512, 1536, 2048))):
        for knot in knots:
            assert abs(curve(knot + .01) - curve(knot - .01)) < 1e-10


def test_layout_law_is_paired_reset_only_and_final_is_blocked():
    with CreativityBackend(config()) as sim:
        for seed in range(8):
            base = None
            for n in (0, 512, 760, 1024, 1536, 2048):
                obs = sim.reset(seed=seed, exposure_intervals=n)
                diagnostic = sim.diagnostics()
                layout = diagnostic["layout"]
                info = layout["curriculum"]
                assert diagnostic["alpha"] == 0.
                assert info["difficulty"] == pytest.approx(layout_difficulty(n))
                assert info["reset_exposure_intervals"] == info["curriculum_exposure_intervals"] == n
                assert info["feasible_routes"] and info["target_visible"]
                paired = (layout["start"], layout["target"], layout["yaw"], info["quantile"])
                if base is None:
                    base = paired
                assert paired == base
                assert layout["obstacle"][1] == pytest.approx(
                    (1 - info["difficulty"]) * info["initial_quantile_m"]
                    + info["difficulty"] * info["final_quantile_m"])
                if n in (0, 1536):
                    reference = sample_layout(seed, 0 if n == 0 else 2048, config())
                    assert layout["obstacle"] == reference["obstacle"]
                if n >= 1536:
                    assert info["all_straight_approaches_blocked"]
                assert not hasattr(obs, "layout")
                if n == 760:
                    sim.advance(6, capture=False)
                    assert sim.exposure_intervals > n
                    assert sim.diagnostics()["layout"] == layout

        early = [sample_layout(seed, 0, config()) for seed in range(64)]
        assert {layout["curriculum"]["direct_path_blocked"] for layout in early} == {False, True}
        assert {tuple(layout["curriculum"]["feasible_routes"]) for layout in early} >= {("left",), ("right",)}
        assert min(l["curriculum"]["target_bearing_rad"] for l in early) < -.2
        assert max(l["curriculum"]["target_bearing_rad"] for l in early) > .2


def test_harvest_keeps_distinct_contacts_and_success_and_reset_clears_events(monkeypatch):
    from numerical_experiment.picar_coaching.scoring import reward_components

    with CreativityBackend(config()) as sim:
        sim.reset(seed=0)
        script_contacts(monkeypatch, sim, {1: (False, True), 2: (True, True), 4: (False, True), 6: (True, False)})
        sim.advance(2, capture=False)
        assert sim.observe().safety_status != "episode_ended"  # Simultaneous contact is not a win.
        assert sim.diagnostics()["unsafe_contact"]
        result = sim.advance(12)
        assert result.terminated and result.end_reason == "success"
        assert result.reward_components.elapsed_s == pytest.approx(6 * DT)
        assert result.timing["unsafe_contact_onsets"] == 2
        assert result.timing["unsafe_contact_s"] == pytest.approx(3 * DT)
        assert result.timing["unsafe_contact_reward_raw"] == -50.
        assert result.timing["success_reward_raw"] == 100.
        assert result.timing["recovered_success"] == result.timing["useful_recovery"] == 1.
        parts = reward_components([6 * DT], [4.], [result.reward_components.terminal_bonus], [0.])
        assert float(parts["encoded"][0]) == pytest.approx((6 * DT * .12 + 50.) / 10.)
        ep = {"layout": sim.diagnostics()["layout"], "rows": [
            {"timing": {"contact": result.timing}, "reward_parts": {"task": float(parts["task"][0])}}]}
        summary = episode_geometry(ep)
        assert summary["visual_reward_raw"] == pytest.approx(6 * DT * .12)
        assert summary["unsafe_contact_reward_raw"] == -50.
        assert summary["success_reward_raw"] == 100.
        assert summary["first_contact_to_separation_s"] == pytest.approx(2 * DT)

        repeated = sim.advance(0)
        assert repeated.terminated and raw_bonus(repeated) == 0.
        assert repeated.timing["unsafe_contact_onsets"] == repeated.timing["unsafe_contact_s"] == 0.
        # An unharvested event belongs only to the old layout.
        sim.reset(seed=1)
        sim.advance(1, capture=False)
        sim.reset(seed=2)
        assert sim.advance(0).timing["episode_unsafe_contact_onsets"] == 0.


@pytest.mark.parametrize("practice,reason,bonus", [(True, "deadline", -26.), (False, "collision", -25.)])
def test_unsafe_precedence_at_deadline(monkeypatch, practice, reason, bonus):
    with CreativityBackend(config(deadline=5 * DT), practice=practice) as sim:
        sim.reset(seed=0)
        script_contacts(monkeypatch, sim, {5: (True, True)})
        result = sim.advance(12, training=False)
        assert result.terminated and not result.truncated and result.end_reason == reason
        assert result.reward_components.elapsed_s == pytest.approx(5 * DT)
        assert raw_bonus(result) == pytest.approx(bonus)
        assert result.timing["success_reward_raw"] == 0.
        assert sim.exposure_intervals == 0.


def test_unassisted_clean_win_and_first_contact_ends_attempt(monkeypatch):
    with CreativityBackend(config(fixed="final_A")) as sim:
        sim.reset(seed=0)
        script_contacts(monkeypatch, sim, {1: (False, True), 2: (True, False)})
        failure = sim.advance(3, training=False)
        assert failure.end_reason == "collision"
        assert failure.reward_components.elapsed_s == pytest.approx(DT)
        sim.reset(seed=1)
        script_contacts(monkeypatch, sim, {2: (True, False)})
        win = sim.advance(3, training=False)
        assert win.end_reason == "success"
        assert raw_bonus(win) == 100.
        assert win.timing["clean_success"] == 1.


@pytest.mark.parametrize("exposure,speed,escape", [(1536., .2, -.1), (0., -.1, .2)])
def test_held_bullet_contacts_charge_once_and_allow_driving_away(exposure, speed, escape):
    with CreativityBackend(config()) as sim:
        obs = sim.reset(seed=0, exposure_intervals=exposure)
        for _ in range(6):
            result = sim.step(drive(sim, speed), training=False)
            assert not result.terminated and not result.reward_components.terminal_potential_zero
        assert result.timing["unsafe_contact_onsets"] == 0.
        assert result.timing["unsafe_contact_s"] == 1.
        assert result.timing["episode_unsafe_contact_onsets"] == 1.
        diag = sim.diagnostics()
        assert diag["first_contact"] == ("barrier" if speed > 0. else "wall")
        impact_position = diag["position_m"][0]
        for _ in range(3):
            after = sim.step(drive(sim, escape), training=False)
            assert after.receipt.accepted and not after.terminated
        assert not sim.diagnostics()["unsafe_contact"]
        assert abs(sim.diagnostics()["position_m"][0] - impact_position) > .2
        assert after.timing["first_contact_to_separation_s"] > 0.
        assert after.timing["useful_recovery"] == 0.
        assert after.observation.session_id == obs.session_id
        assert sim.exposure_intervals == exposure


def test_recoverable_reward_survives_fallback_without_becoming_terminal(monkeypatch):
    import torch

    from numerical_experiment.picar_coaching.transitions import decision_returns
    from src.continual.picar_math import time_discounts

    with CreativityBackend(config(period=DT)) as sim:
        sim.reset(seed=0)
        script_contacts(monkeypatch, sim, {2: (False, True), 4: (True, False)})
        first = sim.step(drive(sim, .2))
        fallback = sim.advance(1)
        next_decision = sim.step(drive(sim, -.1))
        assert first.receipt.accepted and next_decision.receipt.accepted
        assert fallback.receipt is None and fallback.observation.safety_status == "fallback_expired"
        assert raw_bonus(fallback) == -25. and not fallback.terminated
        prefix = [first, fallback, next_decision]
        dt = [r.reward_components.elapsed_s for r in prefix]
        discount = time_discounts(torch.tensor(dt, dtype=torch.float64))
        records = decision_returns([raw_bonus(r) / 10 for r in prefix], discount,
                                   [r.terminated for r in prefix], [True, False, True])
        assert [(r["first"], r["last"]) for r in records] == [(0, 1), (2, 2)]
        assert float(records[0]["reward"]) == pytest.approx(-2.5 * float(discount[0]))
        assert float(records[0]["discount"]) > 0.
        assert sim.advance(1).terminated


def test_footprint_needs_entire_vehicle_beyond_barrier():
    with CreativityBackend(config(fixed="final_A"), practice=True) as sim:
        sim.reset(seed=0)
        barrier_x = sim.diagnostics()["layout"]["obstacle"][0]

        def move(x):
            # Position a test fixture; production transitions never teleport.
            sim._p.resetBasePositionAndOrientation(sim.vehicle_id, [x, .7, .045], [0, 0, 0, 1],
                                                    physicsClientId=sim.client_id)

        move(barrier_x + .14)
        first = sim.advance(1)
        assert first.timing["passed_barrier"] == 0.
        move(barrier_x + .32)
        after = sim.advance(1)
        assert after.timing["clean_passage"] == 1.
        ep = {"layout": sim.diagnostics()["layout"], "rows": [
            {"timing": {"contact": result.timing}} for result in (first, after)]}
        summary = episode_geometry(ep)
        assert summary["blocked"] and summary["clean_passage"]
        assert summary["clean_closest_approach_m"] < first.timing["clean_closest_approach_m"]


def test_snapshot_replays_unharvested_contact_and_rearms_after_separation():
    with CreativityBackend(config(fixed="final_A"), practice=True) as sim:
        sim.reset(seed=0)
        for _ in range(3):
            sim.step(drive(sim, .2), training=False)
        obs = sim.observe()
        command = RobotCommand(sim.run_id, obs.session_id, 3, obs.observation_id, drive(sim, .2),
                               sim.time_s, 1., sim.time_s + 1.)
        assert sim.command(command).accepted
        sim.advance(240, training=False, capture=False)
        snapshot = sim.snapshot()
        with CreativityBackend.from_snapshot(snapshot) as restored:
            assert restored.practice and restored.snapshot() == snapshot
            assert restored.diagnostics() == sim.diagnostics()
            for client in (sim, restored):
                harvest = client.advance(0)
                assert raw_bonus(harvest) == -25.
                assert harvest.timing["unsafe_contact_onsets"] == 1.
                assert raw_bonus(client.advance(0)) == 0.
                client.step(drive(client, -.1), training=False)
                assert not client.diagnostics()["unsafe_contact"]
                for _ in range(2):
                    client.step(drive(client, .2), training=False)
                assert client.diagnostics()["unsafe_contact_onsets"] == 2


def test_worker_fixed_practice_mode_survives_restore():
    cfg = config(fixed="mid_A", realtime=True)
    with CreativityWorker(cfg, practice=True) as worker:
        worker.reset(seed=0, exposure_intervals=10., training=False)
        worker.pause()
        snapshot = worker.snapshot()
        before = worker.diagnostics()
        assert before["practice"] and before["layout_difficulty"] == .5
    with CreativityWorker(cfg, practice=True) as worker:
        worker.restore(snapshot)
        after = worker.diagnostics()
        assert after["practice"] and not after["worker_active"]
        assert after["layout"] == before["layout"]
        assert after["physics_ticks"] == before["physics_ticks"]
