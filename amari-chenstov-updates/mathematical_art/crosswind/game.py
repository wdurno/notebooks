"""Fixed-tick, batched Crosswind. No display or torch dependency."""

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np


OBSERVATION_NAMES = (
    "position", "velocity", "next_center", "next_time", "second_center",
    "second_time", "wind", "remaining_time",
)
ACTION_NAMES = ("left", "coast", "right")
OBSERVATION_SIZE = len(OBSERVATION_NAMES)
# Use the values emitted by observe() so upcasting a stored probe does not
# change its group at the two exactly representable game-clock boundaries.
_LATE_LIMIT = float(np.float32(1 / 3))
_MIDDLE_LIMIT = float(np.float32(2 / 3))


def seed_for(seed, stream, index=0):
    """Stable, named 63-bit seeds, including for independently addressed episodes."""
    data = f"crosswind-v1:{int(seed)}:{stream}:{int(index)}".encode("utf-8")
    return int.from_bytes(blake2b(data, digest_size=8).digest(), "little") % (1 << 63)


@dataclass(frozen=True)
class GameConfig:
    crossings: int = 6
    ticks_per_ring: int = 24
    tick_seconds: float = 1 / 30
    damping: float = 0.88
    thrust: float = 0.012
    velocity_limit: float = 0.085
    wind_limit: float = 0.005
    wind_persistence: float = 0.91
    wind_innovation: float = 0.00155
    center_limit: float = 0.77
    clearance: float = 0.145

    def __post_init__(self):
        if (self.crossings < 3 or self.ticks_per_ring < 3 or self.tick_seconds <= 0
                or not 0 < self.damping < 1 or self.thrust <= 0
                or self.velocity_limit <= 0 or self.wind_limit <= 0
                or not 0 <= self.wind_persistence < 1 or self.wind_innovation < 0
                or not 0.53 < self.center_limit < 1
                or not 0 < self.clearance < 1 - self.center_limit):
            raise ValueError("invalid Crosswind game configuration")

    @property
    def horizon(self):
        return self.crossings * self.ticks_per_ring


def approach_group(observations):
    """Zero-based early/middle/late group; terminal (not acted) maps to late.

    Works on numpy arrays and torch tensors without altering dtype or device
    of the input. Times are fractions of a ring interval.
    """
    time = observations[..., 3]
    return (time <= _MIDDLE_LIMIT) * 1 + (time <= _LATE_LIMIT) * 1


@dataclass(frozen=True)
class Course:
    episode_seeds: tuple[int, ...]
    centers: np.ndarray               # (episode, crossing)
    wind: np.ndarray                  # (episode, state tick)
    initial_position: np.ndarray     # (episode,)
    initial_velocity: np.ndarray     # (episode,)


def sample_course(episode_seeds, game=GameConfig()):
    """Sample layouts, gusts and reset states from independent named streams."""
    seeds = tuple(map(int, episode_seeds))
    if not seeds:
        raise ValueError("at least one episode seed is required")
    centers = np.empty((len(seeds), game.crossings), dtype=np.float64)
    wind = np.empty((len(seeds), game.horizon + 1), dtype=np.float64)
    position = np.empty(len(seeds), dtype=np.float64)
    velocity = np.empty(len(seeds), dtype=np.float64)
    innovations = np.empty_like(wind[:, 1:])
    wind_sd = game.wind_innovation / np.sqrt(1 - game.wind_persistence**2)
    for i, seed in enumerate(seeds):
        layout = np.random.default_rng(seed_for(seed, "layout"))
        gusts = np.random.default_rng(seed_for(seed, "gusts"))
        reset = np.random.default_rng(seed_for(seed, "reset"))
        sign = layout.choice((-1.0, 1.0))
        centers[i, 0] = sign * layout.uniform(0.32, 0.53)
        # A reversal followed by a counter-turn guarantees travel in both
        # directions, even when all the subsequent proposals favor one side.
        for j in range(1, game.crossings):
            direction = -sign if j == 1 else sign if j == 2 else layout.choice((-1., 1.))
            center = centers[i, j - 1] + direction * layout.uniform(0.30, 0.66)
            limit = game.center_limit
            centers[i, j] = np.clip(center, -limit, limit)
        wind[i, 0] = np.clip(gusts.normal(0, wind_sd), -game.wind_limit, game.wind_limit)
        innovations[i] = gusts.normal(0, game.wind_innovation, game.horizon)
        position[i] = reset.uniform(-0.16, 0.16)
        velocity[i] = reset.uniform(-0.008, 0.008)
    for t in range(game.horizon):
        wind[:, t + 1] = np.clip(
            game.wind_persistence * wind[:, t] + innovations[:, t],
            -game.wind_limit, game.wind_limit,
        )
    for array in centers, wind, position, velocity:
        array.setflags(write=False)
    return Course(seeds, centers, wind, position, velocity)


def crossing_reward(start, end, center, clearance, fraction=1.0):
    """Evaluate clearance at the crossing instant along a tick segment."""
    at_ring = start + fraction * (end - start)
    return np.where(np.abs(at_ring - center) <= clearance, 1, -1).astype(np.int8)


class Crosswind:
    """A batch of courses that start and finish together on a shared clock.

    ``step`` takes categorical action indices (0/1/2) and returns
    ``(observation, reward_vector, done)``. Crossings fall on right tick
    endpoints. Walls stop outward motion at x=+/-1 without a penalty.
    """

    def __init__(self, episode_seeds=None, *, game=GameConfig(), course=None):
        if (episode_seeds is None) == (course is None):
            raise ValueError("supply episode_seeds or a precomputed course")
        self.game = game
        self.course = sample_course(episode_seeds, game) if course is None else course
        size = len(self.course.episode_seeds)
        if (size == 0 or self.course.centers.shape != (size, game.crossings)
                or self.course.wind.shape != (size, game.horizon + 1)
                or self.course.initial_position.shape != (size,)
                or self.course.initial_velocity.shape != (size,)):
            raise ValueError("course does not match Crosswind configuration")
        self.reset()

    def reset(self):
        self.tick = 0
        self.position = self.course.initial_position.copy()
        self.velocity = self.course.initial_velocity.copy()
        return self.observe()

    @property
    def done(self):
        return self.tick == self.game.horizon

    def observe(self):
        cfg = self.game
        j = self.tick // cfg.ticks_per_ring
        x = np.zeros((len(self.position), OBSERVATION_SIZE), dtype=np.float32)
        x[:, 0] = self.position
        x[:, 1] = self.velocity / cfg.velocity_limit
        x[:, 6] = self.course.wind[:, self.tick] / cfg.wind_limit
        x[:, 7] = (cfg.horizon - self.tick) / cfg.horizon
        if j < cfg.crossings:
            remaining = 1 - (self.tick % cfg.ticks_per_ring) / cfg.ticks_per_ring
            x[:, 2] = self.course.centers[:, j]
            x[:, 3] = remaining
            if j + 1 < cfg.crossings:
                x[:, 4] = self.course.centers[:, j + 1]
                x[:, 5] = remaining + 1
        # A zero time says that a ring is not available, even if its padded
        # center happens to match the center of a real ring.
        return x

    def step(self, actions):
        if self.done:
            raise RuntimeError("episode finished; reset before stepping again")
        actions = np.asarray(actions)
        if (actions.shape != self.position.shape or actions.dtype.kind not in "iu"
                or np.any(actions < 0) or np.any(actions >= len(ACTION_NAMES))):
            raise ValueError("expected one integer action in [0, 2] per episode")
        cfg = self.game
        start = self.position
        velocity = np.clip(
            cfg.damping * self.velocity + cfg.thrust * (actions.astype(np.int8) - 1)
            + self.course.wind[:, self.tick], -cfg.velocity_limit, cfg.velocity_limit,
        )
        end = start + velocity
        self.position = np.clip(end, -1, 1)
        self.velocity = np.where((end <= -1) | (end >= 1), 0, velocity)
        self.tick += 1
        if self.tick % cfg.ticks_per_ring == 0:
            center = self.course.centers[:, self.tick // cfg.ticks_per_ring - 1]
            reward = crossing_reward(start, self.position, center, cfg.clearance)
        else:
            reward = np.zeros(len(start), dtype=np.int8)
        return self.observe(), reward, self.done


def scripted_actions(observations, game=GameConfig()):
    """Quantized velocity tracking from public state only; brake near the target."""
    error = observations[:, 2] - observations[:, 0]
    time = observations[:, 3] * game.ticks_per_ring
    desired = np.clip(error / np.clip(time * 0.43, 3.5, 7.0),
                      -game.velocity_limit, game.velocity_limit)
    acceleration = (desired - game.damping * observations[:, 1] * game.velocity_limit
                    - observations[:, 6] * game.wind_limit)
    return 1 + (acceleration > game.thrust / 2).astype(np.int8) - (
        acceleration < -game.thrust / 2).astype(np.int8)
