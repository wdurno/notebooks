"""Joint Crosswind mean dynamics, with a restartable original-update clock."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .campaign_state import file_hash, read
from .crosswind import Trainer, prediction_embedding, rollout, seed_for
from .crosswind._io import atomic_write
from .crosswind.game import OBSERVATION_SIZE
from .crosswind.training import rewards_to_go


_SCHEMA = 1
_DRAW_LAW = "living-flow-batch-at-rational-tick-v1"
_CHUNK = 4
_STAGES = ("rollout", "gradients", "integration", "probes")


def _batch_seeds(seed, step, subdivisions, J, episodes):
    # Equal physical times share the prefix of batch draws. New fractional
    # times get independent randomness, even within the same integer tick.
    gcd = math.gcd(step, subdivisions)
    stream = f"{_DRAW_LAW}/{step // gcd}/{subdivisions // gcd}"
    return [tuple(seed_for(seed_for(seed, stream, j), "episode", e)
                  for e in range(episodes)) for j in range(J)]


class _AdamBlock:
    def __init__(self, optimizer):
        if not isinstance(optimizer, torch.optim.Adam) or len(optimizer.param_groups) != 1:
            raise ValueError("Expected one original Adam parameter group per block")
        group = optimizer.param_groups[0]
        if (group["weight_decay"] or group["amsgrad"] or group["maximize"]
                or group.get("decoupled_weight_decay") or optimizer.state):
            raise ValueError("Expected the original, unstepped Adam optimizer")
        self.params = tuple(group["params"])
        self.alpha, self.eps = float(group["lr"]), float(group["eps"])
        self.betas = tuple(group["betas"])
        if (not all(0 < beta < 1 for beta in self.betas)
                or not math.isfinite(self.alpha) or self.alpha <= 0
                or not math.isfinite(self.eps) or self.eps <= 0):
            raise ValueError("Invalid Adam learning rate, beta or epsilon")
        self.log_betas = tuple(math.log(beta) for beta in self.betas)
        count = sum(p.numel() for p in self.params)
        self.m = torch.zeros(count, dtype=torch.float64, device=self.params[0].device)
        self.v = torch.zeros_like(self.m)

    @property
    def settings(self):
        return {"alpha": self.alpha, "betas": list(self.betas), "epsilon": self.eps}

    @torch.no_grad()
    def advance(self, first, second, *, h, time_after):
        beta_step = [-math.expm1(h * log_beta) for log_beta in self.log_betas]
        correction = [-math.expm1(time_after * log_beta) for log_beta in self.log_betas]
        self.m.lerp_(first, beta_step[0])
        self.v.lerp_(second, beta_step[1])
        direction = (self.m / correction[0]) / ((self.v / correction[1]).sqrt() + self.eps)
        self._move(direction, h)

    def _move(self, direction, h):
        if not torch.isfinite(direction).all():
            raise FloatingPointError("Nonfinite joint mean-dynamics step")
        for p, d in zip(self.params, direction.split([p.numel() for p in self.params])):
            # Form the full step before rounding into the recorded actor dtype.
            p.add_((-h * self.alpha * d).view_as(p))

    def restore(self, first, second):
        if (first.shape != self.m.shape or second.shape != self.v.shape
                or first.dtype != self.m.dtype or second.dtype != self.v.dtype
                or not torch.isfinite(first).all() or not torch.isfinite(second).all()
                or torch.any(second < 0)):
            raise ValueError("Invalid moment state in flow checkpoint")
        self.m.copy_(first)
        self.v.copy_(second)


def _clipped_gradient(coach, states, actions, returns, time_weight):
    # This is the frozen-state loss and clipping in Trainer.update; neither
    # optimizer is used here, and the critic baseline is pre-update and detached.
    with torch.enable_grad():
        logits = coach.actor(states).reshape(*actions.shape, 3)
        log_probs = logits.log_softmax(dim=-1)
        chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        values = coach.critic(states).reshape_as(returns)
        advantage = returns - values.detach()
        actor_loss = -(time_weight * (advantage * chosen + coach.config.entropy_weight * entropy)).mean()
        critic_loss = F.mse_loss(values, returns)
        if not (torch.isfinite(actor_loss) & torch.isfinite(critic_loss)):
            raise FloatingPointError("nonfinite Crosswind loss: neither block updated")
        coach.actor.zero_grad(set_to_none=True)
        coach.critic.zero_grad(set_to_none=True)
        (actor_loss + critic_loss).backward()
    blocks = (coach.actor_params, tuple(coach.critic.parameters()))
    for params in blocks:
        torch.nn.utils.clip_grad_norm_(params, coach.config.max_grad_norm, error_if_nonfinite=True)
    return tuple(torch.cat([p.grad.detach().reshape(-1) for p in params]).double()
                 for params in blocks)


def _gradient_moments(coach, batch_seeds, profile, progress, *, chunk=_CHUNK):
    """Pool whole-batch clipped gradients at one fixed actor/critic state."""
    p = next(coach.actor.parameters())
    episodes = coach.config.episodes_per_batch
    time_weight = coach.config.discount ** torch.arange(coach.game.horizon, device=p.device,
                                                        dtype=p.dtype)
    first = second = None
    for start in range(0, len(batch_seeds), chunk):
        seeds = batch_seeds[start:start + chunk]
        t = time.monotonic()
        flight = rollout(coach.actor, [s for batch in seeds for s in batch], game=coach.game)
        profile["rollout"] += time.monotonic() - t
        t = time.monotonic()
        for j in range(len(seeds)):
            part = slice(j * episodes, (j + 1) * episodes)
            states = torch.from_numpy(flight.observations[part, :-1]).to(p).reshape(-1, OBSERVATION_SIZE)
            actions = torch.from_numpy(flight.actions[part]).to(device=p.device, dtype=torch.long)
            returns = torch.from_numpy(rewards_to_go(flight.rewards[part], coach.config.discount)).to(p)
            gradients = _clipped_gradient(coach, states, actions, returns, time_weight)
            if first is None:
                first = [torch.zeros_like(x) for x in gradients]
                second = [torch.zeros_like(x) for x in gradients]
            for mean, raw_second, grad in zip(first, second, gradients):
                mean.add_(grad)
                raw_second.addcmul_(grad, grad)
        profile["gradients"] += time.monotonic() - t
        progress(min(start + chunk, len(batch_seeds)))
    return [(mean.div_(len(batch_seeds)), raw_second.div_(len(batch_seeds)))
            for mean, raw_second in zip(first, second)]


def _load_bank(path, parameter):
    with np.load(path, allow_pickle=False) as bank:
        states, weights = bank["states"], bank["weights"]
    if (states.ndim != 2 or states.shape[1] != OBSERVATION_SIZE or not len(states)
            or weights.shape != (len(states),) or not np.isfinite(states).all()
            or not np.isfinite(weights).all() or np.any(weights <= 0)
            or not np.isclose(weights.sum(dtype=np.float64), 1., rtol=0., atol=1e-7)):
        raise ValueError(f"Invalid fixed prediction bank: {path}")
    return torch.from_numpy(states).to(parameter), torch.from_numpy(weights).to(parameter)


@torch.no_grad()
def _observe(actor, inputs):
    row = torch.cat([prediction_embedding(actor, *bank) for bank in inputs]).cpu().numpy()
    if not np.isfinite(row).all():
        raise FloatingPointError("Nonfinite full prediction-space observation")
    return row


def _json(path, data):
    payload = json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    atomic_write(path, lambda f: f.write(payload), replace=True)


def _load_output(path, info):
    if (file_hash(path / "flow.npz") != info["predictions_sha256"]
            or file_hash(path / "flow-state.pt") != info["state_sha256"]):
        raise ValueError(f"Corrupt completed flow artifacts: {path}")


def _load_state(path):
    return torch.load(path / "flow-state.pt", map_location="cpu", weights_only=True)


def _restore(coach, blocks, state):
    coach.actor.load_state_dict(state["actor"])
    coach.critic.load_state_dict(state["critic"])
    for block, (m, v) in zip(blocks, state["moments"], strict=True):
        block.restore(m, v)


def _save_state(path, coach, blocks, identity, step, profile, trace_hash):
    state = dict(identity=identity, step=step, profile=profile, trace_sha256=trace_hash,
                 actor=coach.actor.state_dict(), critic=coach.critic.state_dict(),
                 moments=[(block.m, block.v) for block in blocks])
    atomic_write(path / "flow-state.pt", lambda f: torch.save(state, f), replace=True)


def _trace_bytes(path, count, row_size):
    with path.open("rb") as stream:
        result = stream.read(count * row_size)
    if len(result) != count * row_size:
        raise ValueError("Prediction journal is behind the accepted flow checkpoint")
    return result


def run_flow(path, initial, banks, *, updates, J, h, seed, beat, prefix=None):
    """Write an integer-tick full-Z flow for two fixed banks into an incomplete unit.

    ``h`` must be the reciprocal of an integer. ``beat`` accepts a progress
    string and may raise to pause. A sealed shorter unit can extend the same
    joint trajectory via ``prefix``. Returns the metadata in ``flow.json``.
    """
    path, initial = Path(path), Path(initial)
    banks = tuple(map(Path, banks))
    updates, J, seed = map(operator.index, (updates, J, seed))
    h = float(h)
    if updates < 0 or J < 1 or len(banks) != 2 or not math.isfinite(h) or not 0 < h <= 1:
        raise ValueError("Expected two banks, nonnegative updates, positive J and 0 < h <= 1")
    subdivisions = round(1 / h)
    if not math.isclose(h, 1 / subdivisions, rel_tol=1e-14):
        raise ValueError("Flow substeps must divide one original update exactly")
    h = 1 / subdivisions
    if (path / "COMPLETED").exists():
        raise ValueError("Cannot write a sealed flow unit")

    spec = dict(schema=_SCHEMA, initial_sha256=file_hash(initial),
                bank_sha256=[file_hash(bank) for bank in banks], seed=seed, J=J, h=h,
                subdivisions=subdivisions, draw_law=_DRAW_LAW, rollout_chunk_batches=_CHUNK,
                torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
                numpy_version=np.__version__)
    identity = dict(spec=spec, updates=updates, prefix=None)
    prefix_step = 0
    if prefix is not None:
        prefix = Path(prefix)
        if not (prefix / "COMPLETED").is_file():
            raise ValueError("Flow prefix must be a sealed unit")
        parent = read(prefix / "flow.json")
        if parent["identity"]["spec"] != spec or not 0 <= parent["updates"] < updates:
            raise ValueError("Flow prefix must use the same joint dynamics and draw schedule")
        _load_output(prefix, parent)
        prefix_step = parent["updates"] * subdivisions
        identity["prefix"] = {"updates": parent["updates"], "metadata_sha256": file_hash(prefix / "flow.json")}

    if (path / "flow.json").is_file():
        done = read(path / "flow.json")
        if done["identity"] != identity:
            raise ValueError("Incompatible settings for existing flow output")
        _load_output(path, done)
        return done

    coach = Trainer.load(initial)
    if coach.step != 0:
        raise ValueError("The mean-dynamics reference must start from update zero")
    blocks = [_AdamBlock(o) for o in (coach.actor_optimizer, coach.critic_optimizer)]
    inputs = [_load_bank(bank, next(coach.actor.parameters())) for bank in banks]
    widths = [len(weights) * 3 for _, weights in inputs]
    dtype = next(coach.actor.parameters()).detach().numpy().dtype
    row_size = sum(widths) * dtype.itemsize
    journal = path / "flow-trace.bin"
    nsteps = updates * subdivisions
    profile = dict.fromkeys(_STAGES, 0.)
    step = prefix_step

    if (path / "flow-state.pt").is_file():
        state = _load_state(path)
        step = state["step"]
        if state["identity"] != identity or not prefix_step <= step <= nsteps:
            raise ValueError("Incompatible settings or clock for existing flow checkpoint")
        trace = hashlib.sha256(_trace_bytes(journal, step // subdivisions + 1, row_size))
        if trace.hexdigest() != state["trace_sha256"]:
            raise ValueError("Corrupt accepted rows of prediction journal")
        _restore(coach, blocks, state)
        profile.update(state["profile"])
    else:
        if prefix is None:
            t = time.monotonic()
            rows = _observe(coach.actor, inputs).tobytes()
            profile["probes"] = time.monotonic() - t
        else:
            state = _load_state(prefix)
            if state["identity"] != parent["identity"] or state["step"] != prefix_step:
                raise ValueError("Prefix checkpoint clock does not match prefix predictions")
            _restore(coach, blocks, state)
            with np.load(prefix / "flow.npz", allow_pickle=False) as saved:
                if not np.array_equal(saved["ticks"], np.arange(parent["updates"] + 1)):
                    raise ValueError("Invalid integer tick axis in the flow prefix")
                inherited = np.concatenate([saved["predictions"], saved["diagnostic_predictions"]], axis=1)
            if inherited.shape != (parent["updates"] + 1, sum(widths)) or inherited.dtype != dtype:
                raise ValueError("Invalid prediction array in the flow prefix")
            rows = inherited.tobytes()
            if hashlib.sha256(rows).hexdigest() != state["trace_sha256"]:
                raise ValueError("Prefix predictions do not match the joint state checkpoint")
        trace = hashlib.sha256(rows)
        atomic_write(journal, lambda f: f.write(rows), replace=True)
        _save_state(path, coach, blocks, identity, step, profile, trace.hexdigest())

    episodes = coach.config.episodes_per_batch
    last_beat = time.monotonic()

    def progress(batches):
        nonlocal last_beat
        now = time.monotonic()
        if now - last_beat >= 2:
            beat(f"Mean flow J={J}, h={h:g}: step {step + 1:,}/{nsteps:,}, {batches}/{J} batches drawn")
            last_beat = now

    beat(f"Mean flow J={J}, h={h:g}: {step:,}/{nsteps:,} numerical steps accepted")
    with journal.open("r+b") as stream:
        for step in range(step, nsteps):
            moments = _gradient_moments(coach, _batch_seeds(seed, step, subdivisions, J, episodes),
                                        profile, progress)
            accepted = step + 1
            t = time.monotonic()
            for block, (first, second) in zip(blocks, moments):
                block.advance(first, second, h=h, time_after=accepted / subdivisions)
            profile["integration"] += time.monotonic() - t
            if accepted % subdivisions == 0:
                t = time.monotonic()
                row = _observe(coach.actor, inputs).tobytes()
                profile["probes"] += time.monotonic() - t
                stream.seek((accepted // subdivisions) * row_size)
                stream.write(row)
                stream.flush()
                os.fsync(stream.fileno())
                trace.update(row)
            # This replacement commits the step, including its row if any.
            _save_state(path, coach, blocks, identity, accepted, profile, trace.hexdigest())
            now = time.monotonic()
            if now - last_beat >= 2 or accepted == nsteps:
                beat(f"Mean flow J={J}, h={h:g}: {accepted:,}/{nsteps:,} numerical steps accepted")
                last_beat = now

    data = np.frombuffer(_trace_bytes(journal, updates + 1, row_size), dtype=dtype).reshape(updates + 1, -1)
    if hashlib.sha256(data.tobytes()).hexdigest() != trace.hexdigest():
        raise ValueError("Prediction journal differs from the committed flow trace")
    atomic_write(path / "flow.npz", lambda f: np.savez_compressed(
        f, ticks=np.arange(updates + 1), predictions=data[:, :widths[0]],
        diagnostic_predictions=data[:, widths[0]:]), replace=True)
    metadata = dict(identity=identity, updates=updates, J=J, h=h, seed=seed,
                    numerical_steps=nsteps, batches=nsteps * J, episodes=nsteps * J * episodes,
                    new_numerical_steps=nsteps - prefix_step,
                    new_episodes=(nsteps - prefix_step) * J * episodes, episodes_per_batch=episodes,
                    profile=profile, seconds=sum(profile.values()), device="cpu", dtype=str(dtype),
                    optimizer=[block.settings for block in blocks], config=asdict(coach.config),
                    game=asdict(coach.game), predictions_sha256=file_hash(path / "flow.npz"),
                    state_sha256=file_hash(path / "flow-state.pt"))
    _json(path / "flow.json", metadata)
    return metadata
