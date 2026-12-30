"""Complete frozen-policy flights, paired scoring and inference-free replay."""

from dataclasses import asdict, dataclass
import json

import numpy as np
import torch

from ._io import atomic_write
from .game import OBSERVATION_SIZE, Crosswind, GameConfig, scripted_actions, seed_for


_ARRAYS = ("observations", "actions", "probabilities", "rewards", "positions",
           "velocities", "wind", "ring_centers", "crossings")


@dataclass(frozen=True)
class Rollout:
    episode_seeds: tuple[int, ...]
    game: GameConfig
    policy_id: str
    mode: str
    observations: np.ndarray   # (episode, tick including terminal, feature)
    actions: np.ndarray        # (episode, acted tick), 0 left / 1 coast / 2 right
    probabilities: np.ndarray  # (episode, acted tick, action), pre-selection
    rewards: np.ndarray        # (episode, acted tick)
    positions: np.ndarray      # (episode, tick including terminal)
    velocities: np.ndarray     # (episode, tick including terminal)
    wind: np.ndarray           # (episode, tick including terminal)
    ring_centers: np.ndarray   # (episode, ring)
    crossings: np.ndarray      # (episode, ring), boolean clean clearance

    @property
    def returns(self):
        return self.rewards.sum(axis=1)

    @property
    def times(self):
        return np.arange(self.game.horizon + 1) * self.game.tick_seconds

    def save(self, path, *, replace=False):
        metadata = dict(schema=1, episode_seeds=self.episode_seeds, game=asdict(self.game),
                        policy_id=self.policy_id, mode=self.mode)
        data = {name: getattr(self, name) for name in _ARRAYS}
        atomic_write(path, lambda handle: np.savez_compressed(
            handle, metadata=json.dumps(metadata, sort_keys=True), **data), replace=replace)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if meta["schema"] != 1:
                raise ValueError("unsupported Crosswind replay schema")
            return cls(tuple(meta["episode_seeds"]), GameConfig(**meta["game"]),
                       meta["policy_id"], meta["mode"], **{name: data[name] for name in _ARRAYS})


def rollout(policy, episode_seeds, *, game=GameConfig(), mode="sample", policy_id=None):
    """Fly complete courses without changing weights. Episode order does not seed RNG.

    The random baseline always samples uniformly; the scripted baseline is
    deterministic. For a learned greedy replay, probabilities still describe
    the categorical model and ``mode`` records the non-sampling decision rule.
    """
    if mode not in ("sample", "greedy"):
        raise ValueError("mode must be sample or greedy")
    module = isinstance(policy, torch.nn.Module)
    if not module and policy not in ("random", "scripted"):
        raise ValueError("expected a torch actor, random, or scripted")
    env = Crosswind(episode_seeds, game=game)
    seeds = env.course.episode_seeds
    count, ticks = len(seeds), game.horizon
    observations = np.empty((count, ticks + 1, OBSERVATION_SIZE), dtype=np.float32)
    actions = np.empty((count, ticks), dtype=np.int8)
    rewards = np.empty_like(actions)
    probabilities = np.empty((count, ticks, 3), dtype=np.float32)
    positions = np.empty((count, ticks + 1), dtype=np.float64)
    velocities = np.empty_like(positions)
    uniforms = None
    if policy == "random" or (module and mode == "sample"):
        uniforms = np.stack([np.random.default_rng(seed_for(seed, "action-sampling")).random(ticks)
                             for seed in seeds], axis=1)
    if module:
        param = next(policy.parameters())
        training = policy.training
        policy.eval()
    obs = env.observe()
    levels = np.eye(3, dtype=np.float32)
    try:
        with torch.inference_mode():
            for t in range(ticks):
                observations[:, t] = obs
                positions[:, t], velocities[:, t] = env.position, env.velocity
                if module:
                    state = torch.from_numpy(obs).to(param)
                    prob = policy(state).softmax(-1).cpu().numpy()
                    if mode == "greedy":
                        action = prob.argmax(-1)
                    else:
                        u = uniforms[t]
                        action = (u >= prob[:, 0]) * 1 + (u >= prob[:, 0] + prob[:, 1]) * 1
                elif policy == "scripted":
                    action = scripted_actions(obs, game)
                    prob = levels[action]
                else:
                    action = (uniforms[t] * 3).astype(np.int8)
                    prob = 1 / 3
                obs, reward, _ = env.step(action)
                actions[:, t], rewards[:, t], probabilities[:, t] = action, reward, prob
    finally:
        if module:
            policy.train(training)
    if not np.isfinite(probabilities).all():
        raise ValueError("acting policy produced nonfinite probabilities")
    observations[:, -1] = obs
    positions[:, -1], velocities[:, -1] = env.position, env.velocity
    name = type(policy).__name__ if module else policy
    effective_mode = mode if module else "sample" if policy == "random" else "greedy"
    return Rollout(seeds, game, policy_id or name, effective_mode, observations, actions,
                   probabilities, rewards, positions, velocities, env.course.wind,
                   env.course.centers, rewards[:, game.ticks_per_ring - 1::game.ticks_per_ring] > 0)


def summarize(flight):
    probs = flight.probabilities.astype(np.float64)
    entropy = -np.sum(probs * np.log(np.maximum(probs, np.finfo(np.float64).tiny)), axis=-1)
    return {
        "episodes": len(flight.episode_seeds),
        "crossing_rate": float(flight.crossings.mean()),
        "mean_return": float(flight.returns.mean()),
        "return_sd": float(flight.returns.std(ddof=1)) if len(flight.episode_seeds) > 1 else None,
        "all_clean_rate": float(flight.crossings.all(axis=1).mean()),
        "action_mix": (np.bincount(flight.actions.ravel(), minlength=3) / flight.actions.size).tolist(),
        "entropy": float(entropy.mean()),
    }


def evaluate(policy, episode_seeds, *, game=GameConfig(), mode="sample", policy_id=None):
    return summarize(rollout(policy, episode_seeds, game=game, mode=mode, policy_id=policy_id))
