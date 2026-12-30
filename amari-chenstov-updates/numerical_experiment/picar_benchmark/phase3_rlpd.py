"""Plan 24 C: RLPD on frozen visual features and measured physical controls.

RLPD components: symmetric prior/online sampling, LayerNorm critics, EMA
targets with a randomized minimum, and multiple critic steps per actor step
(Ball et al., ICML 2023, https://proceedings.mlr.press/v202/ball23a.html).
PiCar adaptations: a frozen-skill residual policy, small networks, bounded
replay, fixed-temperature entropy on the squashed *residual*, no entropy in
the Bellman backup, and a configurable, deadline-limited update schedule.
Projection is many-to-one; residual entropy is not physical-control entropy.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from src.seeding import derive_seed_map

from .phase3_types import project

if TYPE_CHECKING:
    from .phase3_types import Frame, Transition


TASKS = ("stop", "passage", "dock")
FRAME_WIDTH = 203
SCHEMA = 1
RNG_NAMES = ("initialization", "prior_replay", "online_replay", "target_subset",
             "target_action", "actor_action", "deployment_exploration")


def _control(value, shape):
    value = _cpu_float(value, shape)
    if not torch.allclose(value, project(value), atol=1e-6, rtol=0.):
        raise ValueError("Expected an admissible normalized physical control")
    return value


def _cpu_float(value, shape):
    if (value.shape != shape or value.device.type != "cpu" or value.dtype != torch.float32
            or not torch.isfinite(value).all()):
        raise ValueError(f"Expected a finite CPU float32 tensor of shape {shape}")
    return value.detach()


def _frame(frame: Frame):
    features = _cpu_float(frame.features, (2, 96))
    controls = _control(frame.controls, (2, 2))
    one_hot = [0.] * len(TASKS)
    one_hot[TASKS.index(frame.task)] = 1.
    visual = (frame.red_span, 0. if frame.blue_center is None else frame.blue_center,
              float(frame.blue_center is not None), frame.elapsed_s / 30.)
    if not all(map(math.isfinite, visual)) or frame.elapsed_s < 0.:
        raise ValueError("Expected finite visual summaries and a nonnegative observation clock")
    return torch.cat((controls.flatten(), features.flatten(), features.new_tensor((*one_hot, *visual))))


def _row(transition: Transition):
    if not math.isfinite(transition.reward) or not 0. <= transition.discount <= 1.:
        raise ValueError("Expected finite public reward and a Bellman discount in [0, 1]")
    if transition.discount and (transition.next_obs.task != transition.obs.task
                                or transition.next_obs.elapsed_s <= transition.obs.elapsed_s):
        raise ValueError("A nonterminal backup needs a later capture of the same task")
    state, next_state = _frame(transition.obs), _frame(transition.next_obs)
    action = _control(transition.action, (2,))
    # Optional private/policy latents are neither inputs nor action labels.
    return torch.cat((state, next_state, action, state.new_tensor((transition.reward, transition.discount))))


class _Actor(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(FRAME_WIDTH, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.head = nn.Linear(hidden, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[2:].fill_(-3.)

    def forward(self, state, generator=None):
        mean, log_std = self.head(self.body(state)).chunk(2, dim=-1)
        if generator is None:
            return self._residual_control(state, mean), None
        log_std = log_std.clamp(-5., 1.)
        noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype, device="cpu").to(mean.device)
        z = mean + log_std.exp() * noise
        # Stable log Jacobian of tanh per coordinate, even for large |z|.
        log_jac = 2. * (math.log(2.) - z - F.softplus(-2. * z))
        log_prob = (-.5 * (noise.square() + math.log(2. * math.pi)) - log_std - log_jac).sum(-1)
        return self._residual_control(state, z), log_prob

    @staticmethod
    def _residual_control(state, z):
        # Candidate zero is the shared owner-neutral default. Scale two allows
        # the bounded residual to reach the opposite end of either coordinate.
        return project(state[..., :2] + 2. * z.tanh())


class _Critics(nn.Module):
    """Independent critics batched over the ensemble axis, not a shared trunk."""

    def __init__(self, count, hidden):
        super().__init__()
        widths = (FRAME_WIDTH + 2, hidden, hidden, hidden, 1)
        self.weight, self.bias = nn.ParameterList(), nn.ParameterList()
        self.norm_weight, self.norm_bias = nn.ParameterList(), nn.ParameterList()
        for width_in, width_out in zip(widths[:-1], widths[1:], strict=True):
            bound = 1. / math.sqrt(width_in)
            self.weight.append(nn.Parameter(torch.empty(count, width_in, width_out).uniform_(-bound, bound)))
            self.bias.append(nn.Parameter(torch.empty(count, 1, width_out).uniform_(-bound, bound)))
            if width_out != 1:
                self.norm_weight.append(nn.Parameter(torch.ones(count, 1, width_out)))
                self.norm_bias.append(nn.Parameter(torch.zeros(count, 1, width_out)))

    def forward(self, state, action, subset=None, *, detach_parameters=False):
        def select(parameter):
            parameter = parameter.detach() if detach_parameters else parameter
            return parameter if subset is None else parameter.index_select(0, subset)

        x = torch.cat((state, action), dim=-1)
        for i, (weight, bias) in enumerate(zip(self.weight, self.bias, strict=True)):
            x = x @ select(weight) + select(bias)
            if i < len(self.norm_weight):
                x = F.layer_norm(x, (x.shape[-1],))
                x = F.relu(x * select(self.norm_weight[i]) + select(self.norm_bias[i]))
        return x.squeeze(-1)


def _portable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map(_portable, value))
    return value


class RLPD:
    """Per-owner learner. Supply the same immutable prior when restoring.

    The caller admits at most one transition per valid execution receipt;
    the wire type has no receipt ID. Both skill candidates are observable;
    neither is an owner label. Actor initialization returns candidate zero
    exactly with explore=False (exploration adds initially small noise).
    """

    def __init__(self, device, seed, prior, *, lr=3e-4, batch_size=64, update_every=1,
                 capacity=4096, learning_starts=8, critics=10, target_subset=2, hidden=64,
                 critic_steps=4, target_tau=.005, alpha=.01):
        integers = (batch_size, update_every, capacity, learning_starts, critics, target_subset,
                    hidden, critic_steps)
        if not all(type(x) is int and x >= 1 for x in integers):
            raise ValueError("Expected positive integer RLPD dimensions and schedule")
        if (batch_size % 2 or learning_starts > capacity or target_subset not in (1, 2)
                or target_subset >= critics or hidden < 2 or not math.isfinite(lr) or lr <= 0.
                or not 0. < target_tau <= 1. or not math.isfinite(alpha) or alpha < 0.):
            raise ValueError("Invalid RLPD replay, optimizer, subset, or entropy configuration")
        if not len(prior):
            raise ValueError("RLPD needs a nonempty immutable prior")
        self.device = torch.device(device)
        self.config = dict(lr=lr, batch_size=batch_size, update_every=update_every, capacity=capacity,
                           learning_starts=learning_starts, critics=critics, target_subset=target_subset,
                           hidden=hidden, critic_steps=critic_steps, target_tau=target_tau, alpha=alpha)
        self.seeds = derive_seed_map(seed, tuple(f"rlpd_{name}" for name in RNG_NAMES))
        self.rng = {name: torch.Generator(device="cpu").manual_seed(self.seeds[f"rlpd_{name}"])
                    for name in RNG_NAMES if name != "initialization"}
        self.prior = torch.stack([_row(t) for t in prior])
        self.prior_fingerprint = hashlib.sha256(self.prior.numpy().tobytes()).hexdigest()
        self.online = torch.empty(capacity, self.prior.shape[1], dtype=torch.float32, device="cpu")
        self.fresh = self.coached = self.actor_updates = self.critic_updates = 0
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seeds["rlpd_initialization"])
            self.actor = _Actor(hidden).to(self.device)
            self.critic = _Critics(critics, hidden).to(self.device)
            self.target = _Critics(critics, hidden).to(self.device).requires_grad_(False)
        self.target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

    @torch.no_grad()
    def act(self, frame: Frame, *, explore: bool) -> torch.Tensor:
        rng = self.rng["deployment_exploration"] if explore else None
        action, _ = self.actor(_frame(frame).to(self.device), rng)
        return action.cpu()

    @property
    def _online_size(self):
        return min(self.fresh, self.config["capacity"])

    def observe(self, transition: Transition) -> None:
        self.online[self.fresh % self.config["capacity"]].copy_(_row(transition))
        self.fresh += 1
        self.coached += int(transition.coached)
        if self.fresh >= self.config["learning_starts"] and self.fresh % self.config["update_every"] == 0:
            self._update()

    def _batch(self):
        half = self.config["batch_size"] // 2
        prior = torch.randint(len(self.prior), (half,), generator=self.rng["prior_replay"], device="cpu")
        online = torch.randint(self._online_size, (half,), generator=self.rng["online_replay"], device="cpu")
        return torch.cat((self.prior[prior], self.online[online])).to(self.device)

    def _target_indices(self):
        count, subset = self.config["critics"], self.config["target_subset"]
        return torch.randperm(count, generator=self.rng["target_subset"], device="cpu")[:subset].to(self.device)

    @torch.no_grad()
    def _bellman(self, next_state, reward, discount):
        next_action, _ = self.actor(next_state, self.rng["target_action"])
        value = self.target(next_state, next_action, self._target_indices()).amin(0)
        # discount already includes gamma from the runner; no double discount.
        return reward + torch.where(discount > 0., discount * value, 0.)

    def _update(self):
        for _ in range(self.config["critic_steps"]):
            state, next_state, action, signals = self._batch().split((FRAME_WIDTH, FRAME_WIDTH, 2, 2), dim=1)
            reward, discount = signals.unbind(-1)
            y = self._bellman(next_state, reward, discount)
            critic_loss = (self.critic(state, action) - y).square().mean(dim=1).sum()
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.critic_opt.step()
            with torch.no_grad():
                for target, critic in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                    target.lerp_(critic, self.config["target_tau"])
            self.critic_updates += 1

        proposal, residual_log_prob = self.actor(state, self.rng["actor_action"])
        q = self.critic(state, proposal, detach_parameters=True).mean(0)
        actor_loss = (self.config["alpha"] * residual_log_prob - q).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self.actor_updates += 1

    def state_dict(self) -> dict:
        """Independent CPU snapshot; the shared immutable prior is fingerprinted."""
        return _portable(dict(schema=SCHEMA, config=self.config, seeds=self.seeds,
                              prior_fingerprint=self.prior_fingerprint, fresh=self.fresh,
                              coached=self.coached, actor_updates=self.actor_updates,
                              critic_updates=self.critic_updates, online=self.online[:self._online_size],
                              actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                              target=self.target.state_dict(), actor_opt=self.actor_opt.state_dict(),
                              critic_opt=self.critic_opt.state_dict(),
                              rng={key: value.get_state() for key, value in self.rng.items()}))

    def load_state_dict(self, state) -> None:
        identity = (state["schema"], state["config"], state["seeds"], state["prior_fingerprint"])
        if identity != (SCHEMA, self.config, self.seeds, self.prior_fingerprint):
            raise ValueError("RLPD checkpoint schema, recipe, seeds, or shared prior mismatch")
        fresh, coached = state["fresh"], state["coached"]
        capacity, starts, cadence = (self.config[k] for k in ("capacity", "learning_starts", "update_every"))
        expected_updates = max(0, fresh // cadence - (starts - 1) // cadence)
        rows = state["online"]
        if (not 0 <= coached <= fresh or rows.shape != (min(fresh, capacity), self.prior.shape[1])
                or rows.dtype != torch.float32 or not torch.isfinite(rows).all()
                or state["actor_updates"] != expected_updates
                or state["critic_updates"] != expected_updates * self.config["critic_steps"]
                or state["rng"].keys() != self.rng.keys()):
            raise ValueError("Inconsistent RLPD checkpoint replay, update schedule, or RNG state")
        state = _portable(state)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.online[:len(rows)].copy_(state["online"])
        for key, generator in self.rng.items():
            generator.set_state(state["rng"][key])
        self.fresh, self.coached = fresh, coached
        self.actor_updates, self.critic_updates = state["actor_updates"], state["critic_updates"]

    def stats(self) -> dict:
        half_draws = self.critic_updates * (self.config["batch_size"] // 2)
        return dict(fresh=self.fresh, coached=self.coached, prior_size=len(self.prior),
                    replay_size=self._online_size, replay_evictions=self.fresh - self._online_size,
                    actor_updates=self.actor_updates, critic_updates=self.critic_updates,
                    prior_draws=half_draws, online_draws=half_draws,
                    realized_critic_utd=self.critic_updates / max(1, self.fresh),
                    trainable_parameters=sum(p.numel() for net in (self.actor, self.critic) for p in net.parameters()),
                    prior_fingerprint=self.prior_fingerprint, named_seeds=dict(self.seeds),
                    recipe=dict(self.config), target_rule="reward + discount * min(random target subset)",
                    entropy="fixed alpha on squashed residual only; no target entropy")
