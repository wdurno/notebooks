from dataclasses import replace

import numpy as np
import pytest

from mathematical_art.crosswind import (
    Crosswind, GameConfig, Rollout, approach_group, crossing_reward, rollout, sample_course,
    seed_for, summarize,
)


def test_course_seed_addressing_and_turns():
    game = GameConfig()
    seeds = [seed_for(25, "geometry-development", i) for i in range(8)]
    original = sample_course(seeds, game)
    reversed_batch = sample_course(seeds[::-1], game)
    for field in ("wind", "centers", "initial_position", "initial_velocity"):
        np.testing.assert_array_equal(getattr(original, field), getattr(reversed_batch, field)[::-1])
    steps = np.diff(original.centers, axis=1)
    assert np.all((steps[:, 0] * steps[:, 1]) < 0)
    assert np.max(np.abs(original.wind)) <= game.wind_limit
    assert not np.array_equal(original.wind[0], original.wind[1])


def test_mirrored_game_and_fixed_tick_end_convention():
    game = GameConfig()
    course = sample_course([7, 8], game)
    mirror = replace(course, centers=-course.centers, wind=-course.wind,
                     initial_position=-course.initial_position,
                     initial_velocity=-course.initial_velocity)
    env = Crosswind(course=course)
    inverse = Crosswind(course=mirror)
    sign = np.array([-1, -1, -1, 1, -1, 1, -1, 1], dtype=np.float32)
    rng = np.random.default_rng(25)
    for t in range(game.horizon):
        action = rng.integers(0, 3, size=2)
        s, r, done = env.step(action)
        s_inv, r_inv, done_inv = inverse.step(2 - action)
        np.testing.assert_array_equal(s * sign, s_inv)
        np.testing.assert_array_equal(r, r_inv)
        assert done == done_inv == (t + 1 == game.horizon)
        np.testing.assert_array_equal(np.abs(r), np.full(2, int((t + 1) % game.ticks_per_ring == 0)))
    np.testing.assert_array_equal(s[:, [2, 3, 4, 5, 7]], np.zeros((2, 5)))
    with pytest.raises(RuntimeError, match="finished"):
        env.step([1, 1])
    np.testing.assert_array_equal(env.reset(), Crosswind(course=course).observe())


def test_clearance_interpolation_wall_behavior_and_approach_breakpoints():
    scores = crossing_reward(np.array([0., 0., 0.]), np.array([0.5, 0.5, 0.5]),
                             np.array([0.125, 0.375, 0.5]), 0.125, fraction=0.5)
    np.testing.assert_array_equal(scores, [1, 1, -1])
    course = sample_course([30])
    env = Crosswind(course=replace(course, initial_position=np.array([0.99]),
                                   initial_velocity=np.array([0.085])))
    env.step(np.array([2]))
    np.testing.assert_array_equal(env.position, [1.0])
    np.testing.assert_array_equal(env.velocity, [0.0])
    with pytest.raises(ValueError, match="integer action"):
        env.step(np.array([0.5]))
    states = rollout("random", [30]).observations
    expected = np.tile(np.repeat([0, 1, 2], 8), 6)
    np.testing.assert_array_equal(approach_group(states[0, :-1]), expected)
    np.testing.assert_array_equal(approach_group(states[0, :-1].astype(np.float64)), expected)
    assert np.all(states[0, -25:, 5] == 0)


def test_replay_matches_physics_and_baseline_gap(tmp_path):
    seeds = list(range(2100, 2132))
    script = rollout("scripted", seeds, policy_id="script-v1")
    random = rollout("random", seeds)
    np.testing.assert_array_equal(script.ring_centers, random.ring_centers)
    np.testing.assert_array_equal(script.wind, random.wind)
    assert summarize(script)["crossing_rate"] - summarize(random)["crossing_rate"] > 0.5

    path = tmp_path / "flight.npz"
    random.save(path)
    with pytest.raises(FileExistsError):
        script.save(path)
    replay = Rollout.load(path)
    assert replay.policy_id == "random"
    assert replay.episode_seeds == tuple(seeds)
    env = Crosswind(replay.episode_seeds, game=replay.game)
    for t in range(env.game.horizon):
        state, reward, _ = env.step(replay.actions[:, t])
        np.testing.assert_array_equal(replay.rewards[:, t], reward)
        np.testing.assert_array_equal(replay.positions[:, t + 1], env.position)
        np.testing.assert_array_equal(replay.observations[:, t + 1], state)
    np.testing.assert_array_equal(replay.times[-1], 4.8)
