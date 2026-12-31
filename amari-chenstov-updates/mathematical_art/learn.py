"""Fit the Crosswind actors and preserve their predictions and flights."""

from __future__ import annotations

from dataclasses import asdict, fields
import os

import numpy as np
import torch

from src.artifacts import _atomic_write_json
from .campaign_state import file_hash, read
from .crosswind import (AdapterActor, GameConfig, Rollout, TrainConfig, Trainer,
                        approach_group, prediction_embedding, rollout, seed_for, summarize)
from .fisher_geometry.endpoint import build_endpoint_chart, projection_diagnostics
from .measure import write_findings
from .scenes import scene, track


def seeds(seed, name, count):
    return [seed_for(seed, name, i) for i in range(count)]


def _write_arrays(destination, **arrays):
    temporary = destination.with_suffix(".tmp.npz")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)


def train(path, name, initial, updates, observe, heartbeat, *, preserve_weights=False):
    """Batch-boundary resume. Cursor commits state and trajectory together."""
    cursor = path / (name + "-cursor.json")
    if cursor.exists():
        last = read(cursor)["step"]
        coach = Trainer.load(path / f"{name}-{last:05d}.pt")
        with np.load(path / f"{name}-{last:05d}.npz") as arrays:
            trace = list(arrays["predictions"])
            scores = list(arrays["scores"])
            if preserve_weights:
                weights = list(arrays["weights"])
        if coach.step != last or len(trace) != last + 1 or len(scores) != last:
            raise ValueError(f"Checkpoint/trajectory mismatch for {name}")
    else:
        coach = initial()
        trace = [observe(coach.actor)]
        scores = []
        if preserve_weights:
            weights = [_actor_vector(coach.actor.state_dict())]

    def record(event):
        weights.append(_actor_vector(event.state))

    while True:
        i = coach.step
        # Save frequently near startup and every 50 complete batches thereafter.
        # Rewrites are restricted to this still-incomplete unit.
        if i == 0 or i == 10 or i % 50 == 0 or i == updates:
            checkpoint = path / f"{name}-{i:05d}.pt"
            coach.save(checkpoint, replace=True)
            arrays = {"predictions": np.asarray(trace), "scores": np.asarray(scores)}
            if preserve_weights:
                if len(weights) != i + 1:
                    raise ValueError(f"Checkpoint/weight trajectory mismatch for {name}")
                arrays["weights"] = np.asarray(weights)
            _write_arrays(path / f"{name}-{i:05d}.npz", **arrays)
            _atomic_write_json(cursor, {"step": i})
            # Keep the first and periodic long-term states, plus the current state.
            for old in path.glob(f"{name}-[0-9][0-9][0-9][0-9][0-9].pt"):
                step = int(old.stem.rsplit("-", 1)[-1])
                if step != i and step % 200 != 0:
                    old.unlink()
                    old.with_suffix(".npz").unlink()
            heartbeat(f"{name}: {i:,}/{updates:,} accepted updates")
        if i >= updates:
            break
        metrics = coach.update(callback=record if preserve_weights else None)
        trace.append(observe(coach.actor))
        scores.append([metrics["crossing_rate"], metrics["mean_return"],
                       metrics["actor_loss"], metrics["critic_loss"], metrics["entropy"]])
    return coach, np.asarray(trace), np.asarray(scores)


def _actor_vector(state):
    # Actor.state_dict has no persistent buffers; check ordering at capture.
    return torch.cat([x.detach().flatten().cpu() for x in state.values()]).numpy()


@torch.inference_mode()
def logits(actor, inputs):
    p = next(actor.parameters())
    return actor(torch.as_tensor(inputs).to(p)).cpu().numpy()


def build_bank(actor, count, seed, target, label):
    flights = {role: rollout(p, seeds(seed, role, max(12, count//20)), policy_id=role)
               for role, p in (("random", "random"), ("scripted", "scripted"), ("actor", actor))}
    generator = np.random.default_rng(seed_for(seed, "bank-index"))
    next_count = iter(np.full(9, count//9) + (np.arange(9) < count % 9))
    states, sources, episodes, times = [], [], [], []
    for role, flight in flights.items():
        obs = flight.observations[:, :-1]
        groups = approach_group(obs)
        for group in range(3):
            pool = np.argwhere(groups == group)
            take = pool[generator.choice(len(pool), next(next_count), replace=False)]
            states.append(obs[take[:, 0], take[:, 1]])
            sources.extend([role] * len(take))
            episodes.extend(np.asarray(flight.episode_seeds)[take[:, 0]])
            times.extend(take[:, 1])
    states = np.concatenate(states)
    rate = np.full(len(states), 1/len(states))
    _write_arrays(target, states=states, weights=rate, groups=approach_group(states),
                  logits=logits(actor, states), episode_ids=np.asarray(episodes), ticks=np.asarray(times),
                  policy_sources=np.asarray(sources), contrast=np.array([-1., 0., 1.]), kappa=np.array(.9),
                  probe_label=np.array(label), game_json=np.array(str(asdict(GameConfig()))))


def _paired_eval(policies, evaluation, path):
    scores = {}
    for label, policy in policies.items():
        episode = rollout(policy, evaluation, policy_id=label)
        scores[label] = summarize(episode)
        episode.save(path / f"flight-{label}.npz", replace=True)
    return scores


def _training_preview(path, scores, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 2.6), layout="constrained")
    for i, (rows, label) in enumerate(zip(scores, labels)):
        size = max(1, len(rows)//60)
        batches = [rows[k:k+size, 0].mean() for k in range(0, len(rows), size)]
        ax.plot(np.minimum(len(rows), np.arange(1, len(batches)+1)*size), batches,
                color=["#226f73", "#bd6d25"][i % 2], label=label)
    ax.set(xlabel="Accepted updates", ylabel="Clean crossings", ylim=(-.01, 1.01))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.spines[["right", "top"]].set_visible(False)
    if len(labels) > 1:
        ax.legend(frameon=False, loc="lower right")
    fig.savefig(path / "crossing-progress.png", dpi=120)
    plt.close(fig)


def foundation_phase(path, settings, s, heartbeat):
    config = TrainConfig(episodes_per_batch=settings["episodes"])
    evaluation = seeds(s["foundation-eval"], "layout", settings["validation"])
    coach, _, scores = train(path, "base", lambda: Trainer(config, seed=s["foundation"]),
                             settings["updates"], lambda _: np.zeros(1, dtype=np.float32), heartbeat)
    results = _paired_eval({"random": "random", "scripted": "scripted", "base": coach.actor},
                           evaluation, path)
    r, c, b = (results[x]["crossing_rate"] for x in ("random", "scripted", "base"))
    qualified = c > r and b >= r + .75*(c-r)
    coach.save(path / "base.pt", replace=True)
    for key, name in (("probe-main", "probes"), ("probe-check", "diagnostic-probes")):
        build_bank(coach.actor, settings["probe_count"], s[key], path / f"{name}.npz", key)
    _training_preview(path, [scores], ["Base"])
    write_findings(path,
        f"**The trained glider cleared {b:.1%} of rings.** On the same {len(evaluation)} "
        f"independent layouts, random cleared {r:.1%} and the scripted controller cleared {c:.1%}. "
        + ("The stochastic actor met the development competence gate. " if qualified else
           "The actor did not meet the competence gate; the report does not label it competent. ")
        + f"The fixed geometry uses {settings['probe_count']} separate states, balanced across "
        "approach phase and three play styles. The plot shows training rollouts.",
        {"qualified": qualified, "evaluation": results, "updates": coach.step,
         "environment_steps": coach.step * config.episodes_per_batch * coach.game.horizon},
        ("crossing-progress.png",))


def inset_from(flight, index=0, *, label=None):
    period = flight.game.ticks_per_ring
    frames = []
    score = 0
    for tick in range(flight.game.horizon + 1):
        if tick:
            score += int(flight.rewards[index, tick-1])
        rings = [[float(center), (j+1)*period - tick, flight.game.clearance]
                 for j, center in enumerate(flight.ring_centers[index])
                 if 0 <= (j+1)*period - tick <= 2*period]
        frames.append({"tick": tick, "x": float(flight.positions[index, tick]),
                       "velocity": float(flight.velocities[index, tick]),
                       "wind": float(flight.wind[index, tick]), "score": score, "rings": rings})
    return {"label": label or flight.policy_id, "frames": frames,
            "bounds": [-1, 1], "windMax": flight.game.wind_limit, "ringHorizon": 2*period,
            "episode_id": str(flight.episode_seeds[index]), "tick_seconds": flight.game.tick_seconds,
            "policy_id": flight.policy_id, "mode": flight.mode}


def tracking_inset(path, foundation, result, seed):
    base = Trainer.load(foundation / "base.pt").actor
    with np.load(result / "exact.npz") as f:
        loc = f["paths"][-1, 0]
        update = len(f["paths"]) - 1
    policy = AdapterActor(base, x=loc)
    show = rollout(policy, seeds(seed, "qualitative-chase", 6),
                   policy_id=f"exact F / learner 1 / update {update}")
    show.save(path / "replay.npz", replace=True)
    index = int(np.argmax(show.returns))
    return inset_from(show, index, label=f"Gold policy · fit {update}")


def adapter_phase(path, foundation, settings, s, heartbeat):
    base = Trainer.load(foundation / "base.pt").actor
    dev = seeds(s["adapter-dev"], "layout", settings["validation"])
    candidate = [(1.15, -1.15), (-1.15, 1.15), (1.15, 1.15), (-1.15, -1.15)]
    trials = [summarize(rollout(AdapterActor(base, x=x), dev))["crossing_rate"] for x in candidate]
    start = candidate[int(np.argmin(trials))]
    config = TrainConfig(episodes_per_batch=settings["episodes"], actor_lr=.01)
    coach, chart, scores = train(
        path, "adapter", lambda: Trainer(config, seed=s["adapter"], actor=AdapterActor(base, x=start)),
        settings["adapter_updates"], lambda x: x.x.detach().cpu().numpy().copy(), heartbeat)
    coach.save(path / "final.pt", replace=True)
    _write_arrays(path / "adapter.npz", path=chart, scores=scores)
    evaluation = seeds(s["adapter-eval"], "layout", settings["validation"])
    outcomes = _paired_eval({"base": base, "displaced": AdapterActor(base, x=start),
                              "trained": coach.actor}, evaluation, path)
    before, after, parent = (outcomes[k]["crossing_rate"] for k in ("displaced", "trained", "base"))
    _training_preview(path, [scores], ["Reward-only adapter"])
    write_findings(path,
        "**The gold path now moves only in response to game rewards.** Displacing the adapter "
        f"reduced clean crossings to {before:.1%} (unmodified base: {parent:.1%}). After training "
        f"the two steering biases, clean crossings were {after:.1%} on the same held-out layouts. "
        "The base network did not change. There is no white line because there is no teacher.",
        {"before": before, "after": after, "base": parent, "development_origin": list(start),
         "candidate_crossing_rates": trials, "evaluation": outcomes}, ("crossing-progress.png",))


def _logit_function(actor, states):
    template = actor.double()
    params = list(template.named_parameters())
    shapes = [(name, p.shape, p.numel()) for name, p in params]
    theta = torch.cat([p.detach().reshape(-1) for _, p in params])
    states = torch.as_tensor(states).double()
    def fun(vector):
        vals = vector.split([size for _, _, size in shapes])
        mapping = {name: v.view(shape) for (name, shape, _), v in zip(shapes, vals)}
        return torch.func.functional_call(template, mapping, (states,))

    return fun, theta


def _feature_function(actor, states, weights):
    logits, theta = _logit_function(actor, states)
    sqrt_weight = torch.as_tensor(weights).double().sqrt()

    def fun(vector):
        log = logits(vector).log_softmax(dim=-1)
        return (2*sqrt_weight[:, None] * (log/2).exp()).flatten()

    return fun, theta


def full_phase(path, foundation, settings, s, heartbeat):
    torch.set_grad_enabled(True)
    with np.load(foundation / "probes.npz") as f:
        states = torch.from_numpy(f["states"]).float()
        mass = torch.from_numpy(f["weights"]).float()
    with np.load(foundation / "diagnostic-probes.npz") as f:
        alt_states = torch.from_numpy(f["states"]).float()
        alt_mass = torch.from_numpy(f["weights"]).float()
    config = TrainConfig(episodes_per_batch=settings["episodes"])
    updates = settings["updates"]
    def observe(actor):
        with torch.no_grad():
            return torch.cat([prediction_embedding(actor, states, mass),
                              prediction_embedding(actor, alt_states, alt_mass)]).numpy()

    histories, scores, ends, initials = [], [], [], []
    for name in ("whole-1", "whole-2"):
        coach, traj, stats = train(path, name, lambda: Trainer(config, seed=s[name]), updates,
                                   observe, heartbeat)
        histories.append(traj)
        scores.append(stats)
        ends.append(coach.actor)
        initials.append(Trainer.load(path / f"{name}-00000.pt").actor)
    evaluation = seeds(s["whole-eval"], "layout", settings["validation"])
    outcomes = _paired_eval({f"{i+1}-{mark}": policy for i in range(2)
                             for mark, policy in (("initial", initials[i]), ("final", ends[i]))},
                           evaluation, path)
    heartbeat("Estimating the fixed endpoint chart")
    feature, theta = _feature_function(ends[0], states, mass)
    cut = states.shape[0] * 3
    primary = histories[0][:, :cut]
    rank = min(32, cut-1)
    radius = .18
    common = {"half_width": radius, "seed": s["endpoint-svd"]}
    chart = build_endpoint_chart(feature, theta, primary, rank=rank, grid_size=31, **common)
    chart2 = build_endpoint_chart(feature, theta, primary, rank=min(64, cut-1), grid_size=17,
                                  **common)
    diagnostics = projection_diagnostics(chart, primary)
    other_rank = projection_diagnostics(chart2, primary)
    paired_chart = projection_diagnostics(chart, histories[1][:, :cut])
    def chart_dict(c):
        return {f.name: np.asarray(getattr(c, f.name)) for f in fields(c)}
    _write_arrays(path / "chart.npz", **chart_dict(chart))
    _write_arrays(path / "sensitivity-chart.npz", **chart_dict(chart2))
    _write_arrays(path / "whole-paths.npz", primary=primary, independent=histories[1][:, :cut],
                  primary_diagnostic=histories[0][:, cut:], independent_diagnostic=histories[1][:, cut:],
                  primary_projected=chart.project(primary),
                  independent_projected=chart.project(histories[1][:, :cut]), **diagnostics)
    # The same fixed fine chart is compared to every other grid node.
    from dataclasses import replace
    subsampled = replace(chart, grid_features=chart.grid_features[::2, ::2])
    coarse = projection_diagnostics(subsampled, primary)
    rank_cosines = np.linalg.svd(chart.basis.T @ chart2.basis, compute_uv=False)
    alt_path = histories[0][:, cut:]
    alt_offset = float(np.linalg.norm(alt_path[0]-alt_path[-1]))
    primary_offset = float(np.linalg.norm(primary[0]-primary[-1]))
    _training_preview(path, scores, ["Featured path", "Independent path"])
    first, last = (outcomes["1-" + v]["crossing_rate"] for v in ("initial", "final"))
    report_metrics = {key: float(value) for key, value in diagnostics.items() if np.isscalar(value)}
    report_metrics.update(heldout=outcomes, mesh_distance_median=float(np.median(diagnostics["distance_to_grid"])),
                          mesh_refinement_max=float(np.max(np.abs(
                              diagnostics["distance_to_grid"]-coarse["distance_to_grid"]))),
                          endpoint_lift_error=float(chart.lift_residual), rank_axis_cosines=rank_cosines.tolist(),
                          whole_rank64_step_fraction=other_rank["step_fraction_full"],
                          independent_step_fraction=paired_chart["step_fraction_full"],
                          primary_initial_final_distance=primary_offset, diagnostic_initial_final_distance=alt_offset)
    write_findings(path,
        f"**Full-network practice improved clean crossings from {first:.1%} to {last:.1%}.** "
        f"The fixed projection retained {diagnostics['offset_fraction_full']:.1%} of squared offsets "
        f"and {diagnostics['step_fraction_full']:.1%} of squared update lengths over the whole run. "
        f"In the last fifth it retained {diagnostics['offset_fraction_late']:.1%} of offsets and "
        f"{diagnostics['step_fraction_late']:.1%} of steps. The underlying path is allowed to leave the sheet. "
        f"On independent probes, initial-to-final predictive displacement was {alt_offset:.3f}, "
        f"versus {primary_offset:.3f} on the film bank.", report_metrics, ("crossing-progress.png",))


def whole_scene(path, foundation, settings, *, global_view=False):
    with np.load(path / "whole-paths.npz") as f, np.load(path / "chart.npz") as chart:
        primary, independent = f["primary_projected"], f["independent_projected"]
        sheet = chart["sheet"]
        if global_view:
            actual = f["primary"]
            mean = actual.mean(axis=0)
            _, _, vectors = np.linalg.svd(actual-mean, full_matrices=False)
            basis = vectors[:3].T
            if basis.shape[1] < 3:
                raise ValueError("global PCA view needs three supported coordinates")
            primary = (actual-chart["origin"]) @ basis
            independent = (f["independent"]-chart["origin"]) @ basis
            sheet = (chart["grid_features"]-chart["origin"]) @ basis
    flight = Rollout.load(path / "flight-1-final.npz")
    first_pool = min(8, len(flight.returns))
    replay = inset_from(flight, int(np.argmax(flight.returns[:first_pool])),
                        label=f"Gold policy · update {settings['updates']:,}")
    subtitle = "Whole-run view" if global_view else "A window onto the full network"
    caption = ("A fixed, whole-run prediction PCA view." if global_view else
               "The path can leave the endpoint sheet.")
    packet = scene("Free Flight", subtitle, caption, sheet,
                   [track(primary, "Accepted policy updates"),
                    track(independent, "Independent run", "replica", opacity=.46)],
                   settings["duration"], {"phase": "4", "probe_hash": file_hash(foundation/"probes.npz"),
                                          "clock": f"{len(primary)-1} updates",
                                          "method": "episodic actor-critic; all policy layers"},
                   inset=replay, projection="3D projection of policy predictions")
    packet["captions"] = [{"start": .17, "end": .89, "text": caption}]
    return packet
