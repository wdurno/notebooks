"""AWAC/EWC initialization on the qualified student's frozen action features."""

from dataclasses import asdict

import numpy as np
import torch
from torch.nn import functional as F

from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_head_awac.likelihood import data_loss, fisher_factor
from numerical_experiment.picar_stm_shape.learner import Learner
from numerical_experiment.picar_stm_shape.model import Heads

from . import foundation as visual, generic, teacher, timing_runtime


EPS = 1e-5
# The Phase 22 ordinary-learner recipe in the new student feature space.
RECIPE = Recipe(capacity=256, batch_size=64, rounds=4, steps=3, learning_rate=.001,
                temperature=1., action_variance=16., critic_variance=16., exploration_std=2.,
                target_rate=.05, rank=64, ridge=.1, pi=.025, fd_strength=12.142951965332031,
                fd_step=.01, integration_draws=4)


def logits(control, device):
    weights = torch.tensor(teacher.action_weights(control), device=device, dtype=torch.float32)
    p = EPS + (1 - 8 * EPS) * weights
    return p[:-1].log() - p[-1].log()


def control_from_residual(base, residual):
    """Map the seven *issued* log-odds, not an inferred latent of a rejected action."""
    if not torch.count_nonzero(residual):
        return base
    absolute = logits(base, residual.device) + residual
    p = torch.cat((absolute, absolute.new_zeros(1))).softmax(0)
    w = (p - EPS).clamp_min(0)
    w[w < 2e-7] = 0
    w /= w.sum()
    steer = float(w[1] - w[0])
    speed = float(w[:3].sum() - w[3])
    return visual.decode([steer, speed])


def create(seed, device):
    heads = Heads("H1", seed, hidden=96).to(device)
    with torch.no_grad():
        heads.actor.ltm.weight.zero_()
        heads.actor.ltm.bias.zero_()
    learner = Learner(heads, RECIPE, seed, "td_fd")
    probe = torch.zeros(96, device=device)
    if torch.count_nonzero(learner.choose(probe, explore=False)):
        raise RuntimeError("The incumbent residual must initialize exactly at zero")
    return learner


def public_potential(observation):
    """Owner-neutral, RGB-only progress proxy that saturates on approach."""
    red, green, blue = generic.rgb(observation).astype(np.int16).transpose(2, 0, 1)
    ball = (red >= 60) & (red - green >= 32) & (red - blue >= 32)
    occupied = np.flatnonzero(ball.any(axis=0))
    # Stop rewarding closer views once the ball is readily visible; never
    # read desired clearance, contact truth, scoring flags, or side labels.
    span = int(occupied[-1] - occupied[0] + 1) if occupied.size else 0
    return min(span / (observation.width * .075), 1.)


def foundation_episode(model, device, scene, choice, profile, rng):
    """Causal transitions under the inherited policy with an owner-neutral sensor reward."""
    context = generic.StudentContext(model, device)
    records = []
    with teacher.environment(scene.task, scene) as env:
        obs = env.reset(seed=scene.seed)
        schedule = timing_runtime.Schedule(env)
        context.observe(obs)
        while not timing_runtime.terminal(env.measurements()) and schedule.armed:
            feature, command = context.predict(choice)
            advanced = schedule.frame(obs, command, timing_runtime.delay_ticks(
                profile, len(records), rng, schedule.dt))
            issued = schedule.last is not None and schedule.last[1].observation_id == obs.observation_id
            if not issued:
                break
            finished = advanced is None
            next_obs = env.observe() if finished else advanced
            if next_obs.physical_time_s <= obs.physical_time_s:
                break
            context.observe(next_obs)
            next_feature, _ = context.predict(choice)
            duration = next_obs.physical_time_s - obs.physical_time_s
            discount = 0. if finished else .98**duration
            reward = .10 * (public_potential(next_obs) - public_potential(obs)) - .002 * duration
            records.append(dict(feature=feature.cpu(), action=torch.zeros(7), next_feature=next_feature.cpu(),
                                reward=reward, discount=discount, elapsed=duration))
            obs = next_obs
            if finished:
                break
    value = 0.
    for transition in reversed(records):
        value = transition["reward"] + transition["discount"] * value
        transition["return"] = value
    return records


def fit_critics(learner, records, updates, rng_seed, *, check=lambda: None,
                first=0, optimizer_state=None, save=lambda *_: None):
    parameters = [param for name, param in learner.heads.named_parameters()
                  if name.startswith(("q1.", "q2.")) and ".ltm." in name]
    opt = torch.optim.AdamW(parameters, lr=.001)
    if optimizer_state is not None:
        opt.load_state_dict(optimizer_state)
    norms = []
    for step in range(first + 1, updates + 1):
        check()
        rng = np.random.default_rng(rng_seed(step))
        samples = [records[i] for i in rng.integers(len(records), size=RECIPE.batch_size)]
        data, design, _ = learner.design(samples)
        q = learner.heads(data["feature"], data["action"])
        pieces = data_loss(q, data["action"], design)
        loss = (pieces["critic"] + pieces["disagreement"]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward(inputs=parameters)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
        opt.step()
        learner.vector = learner.coordinates.vector()
        learner.target.lerp_(learner.vector, RECIPE.target_rate)
        learner.anchor = learner.vector[learner.ltm].clone()
        norms.append(float(norm))
        if step % 100 == 0 or step == updates:
            save(step, opt.state_dict(), float(loss.detach()))
    return norms


def archive_chunk(learner, records, initial_count):
    data, design, _ = learner.design(records, generator="fisher")
    draws = torch.randn((len(records), RECIPE.integration_draws, 7), device=learner.device,
                        generator=learner.generators["fisher"])
    rows = [fisher_factor(learner.coordinates, learner.vector, h, weight,
                          RECIPE.action_variance, RECIPE.critic_variance, noise)[learner.ltm]
            for h, weight, noise in zip(data["feature"], design.weights, draws, strict=True)]
    factor = torch.cat(rows, dim=1) / np.sqrt(len(records))
    n = initial_count + len(records)
    # Arithmetic average over unique initialization transitions; online pi
    # and retirement are deliberately unused here.
    return learner.archive.update(factor, alpha=initial_count / n, beta=len(records) / n)


def diagnostics(learner, records):
    data, design, _ = learner.design(records)
    out = learner.coordinates.predict(learner.vector, data["feature"], data["action"])
    critic_loss = float(F.mse_loss((out["q1"] + out["q2"]) / 2, design.targets))
    chosen = int(learner.archive.diagonal.argmax())
    probe = torch.zeros_like(learner.anchor)
    probe[chosen] = .01
    penalty = float(.5 * learner.archive.quadratic(probe))
    fisher = learner.archive.diagnostics()
    if not np.isfinite(critic_loss) or not bool(torch.isfinite(learner.archive.diagonal).all()):
        raise RuntimeError("Nonfinite incumbent readiness estimate")
    return dict(critic_td_mse=critic_loss, fisher_trace=float(learner.archive.diagonal.sum()),
                probe_penalty=penalty, rank=fisher.get("rank"), recipe=asdict(RECIPE),
                retired=learner.retired)
