"""Development-only, disposable counterfactual rollouts."""

import copy
import math
from pathlib import Path

import torch

from numerical_experiment.picar.fix2_data import observation_row
from numerical_experiment.picar_head_awac.data import append_history, unpack_history
from numerical_experiment.picar_coaching.scoring import reward_components
from numerical_experiment.picar_coaching.trajectory import time_discounts
from numerical_experiment.picar.storage import FrameStore

from .acquisition import Acquisition, control, generator
from .config import seed
from .design import critic_coordinates, score_candidates
from .environment import CreativityBackend


def situations(summary, maximum=24):
    """Preselect by time and contact, without looking at branch outcomes."""
    episodes = summary["episodes"]
    buckets = {}
    for episode in episodes:
        payload = torch.load(episode["episode_artifact"], weights_only=True, map_location="cpu")
        eligible = [(i, r) for i, r in enumerate(payload["rows"][:-1])
                    if r.get("next_history") and not r["terminal"]]
        if not eligible:
            continue
        difficulty = round(episode["difficulty"] * 2)
        for stage, (i, row) in zip(("approach", "later"), (eligible[0], eligible[-1])):
            contact = row["timing"].get("contact", {}).get("unsafe_contact_onsets", 0)
            group = "contact" if contact else stage
            buckets.setdefault((difficulty, group), []).append(
                (episode["episode_artifact"], i, group, row["id"]))
    result, seen = [], set()
    while buckets and len(result) < maximum:
        for key in sorted(buckets):
            rows = buckets[key]
            path, i, group, identity = rows.pop(0)
            if identity not in seen:
                result.append((path, i, group))
                seen.add(identity)
            if not rows:
                del buckets[key]
            if len(result) == maximum:
                break
    return result


def load_case(path, i):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    frames = FrameStore(Path(path).parent.parent / "frames", readonly=True)
    row = payload["rows"][i]
    return payload["frames"][i], unpack_history(row["next_history"], frames)


def rollout(snapshot, history, z, learner, features, scorer, check, *, case, jitter=0.,
            commitment=1):
    """First action, then fixed continuation; the simulation clock is explicit."""
    h = copy.deepcopy(history)
    movement, contact = 0., 0
    raw_return, weight = 0., 1.
    first = None
    with CreativityBackend.from_snapshot(snapshot) as sim:
        tick = round(sim.config.control_interval_s / sim.config.physics_dt_s)
        initial = sim.diagnostics()["position_m"]
        for i in range(10):
            check()
            if i >= commitment:
                noise = torch.randn((7,), generator=generator(seed(case), str(i))) * jitter
                command = learner.choose(features(h), explore=False) + noise
            else:
                command = z
            # Issue the command, then advance a complete fixed physical interval.
            observation = sim.observe()
            from src.robotics.protocol import RobotCommand
            receipt = sim.command(RobotCommand(sim.run_id, observation.session_id, sim._highwater + 1,
                observation.observation_id, control(command), sim.time_s, sim.config.control_interval_s,
                sim.time_s + sim.config.control_interval_s))
            if not receipt.accepted:
                raise RuntimeError("diagnostic proposal was not executed")
            result = sim.advance(tick, training=False)
            post = observation_row(result.observation, previous_time=observation.capture_time_s)
            q = scorer.score_rgb(post["rgb"])["score"]
            r = float(reward_components([result.reward_components.elapsed_s], [q],
                [result.reward_components.terminal_bonus], [0.])["task"][0])
            d = float(time_discounts(torch.tensor([result.reward_components.elapsed_s], dtype=torch.float64))[0])
            h = append_history(h, post, 4)
            if first is None:
                first = {"next_feature": features(h), "reward": torch.tensor(r / 10),
                         "discount": torch.tensor(0. if result.terminated else d)}
            raw_return += weight * r
            weight *= d
            contact += int(result.timing.get("unsafe_contact_onsets", 0))
            if result.terminated:
                break
        now = sim.diagnostics()["position_m"]
        movement = math.dist(initial[:2], now[:2])
    return {**first, "observed_return": raw_return, "new_contact_onsets": contact,
            "movement_m": movement, "end_reason": result.end_reason}


def run_branches(runner, pilot, store, check):
    learner, acquisition = runner.learner, runner.acquisition
    base = copy.deepcopy(learner.state_dict())
    cases = situations(pilot)
    if not cases:
        raise ValueError("no eligible development branch states")
    state = store.load_checkpoint(trusted=True) or {"rows": [], "cases": cases, "cursor": 0}
    if state["cases"] != cases:
        raise ValueError("development branch inventory differs on resume")
    for i in range(state["cursor"], len(cases)):
        path, index, group = cases[i]
        snapshot, history = load_case(path, index)
        feature = runner.features(history)
        acquisition.begin(learner, runner.s["replay"])
        candidates = acquisition.candidates(learner, feature, i)
        actions = critic_coordinates(learner, feature.flatten(), candidates)
        scores = acquisition.scores(learner, feature, candidates)
        order = list(dict.fromkeys((0, int(scores.v.argmax()), int(scores.c.argmax()),
                                   int(actions.q_min.argmax()))))
        order += [j for j in torch.argsort(scores.c, descending=True).tolist() if j not in order]
        order = order[:4]
        # Separate paired continuations estimate the probe gap. These do not
        # contribute an observation, a training reward or precision update.
        probe = [order[0], order[1]]
        x = actions.x[probe].flatten(1)
        m = actions.q_min[probe]
        local = score_candidates(acquisition.precision, actions.x, (x[0]-x[1])[None],
                                 (m[0]-m[1])[None], [1.])

        def weights():
            q = critic_coordinates(learner, feature.flatten(), candidates[probe]).q_min
            mean = learner.choose(feature, explore=False)
            log_density = -(candidates[probe] - mean).square().sum(-1) / (2*learner.recipe.action_variance)
            return float(q[0]-q[1]), float(log_density[0]-log_density[1])

        reference = [rollout(snapshot, history, candidates[j], learner, runner.features, runner.scorer,
                             check, case=f"probe:{i}", jitter=.25)["observed_return"] / 10 for j in probe]
        truth = reference[0] - reference[1]
        gap, actor = weights()
        before_return = reference[int(gap < 0)]
        background = runner.s["replay"][-min(32, len(runner.s["replay"])):]
        results = []
        if i < 4:
            control_j = int(scores.c.argmax())
            coherent = rollout(snapshot, history, candidates[control_j], learner, runner.features,
                runner.scorer, check, case=f"commitment:{i}", commitment=3)
            results.append({"case_id": f"{group}-{i+1}", "candidate": f"{control_j} (3 intervals)",
                "ordinary": False, "observed_return": coherent["observed_return"],
                "note": "Commitment diagnostic only; no added TD observation"})
        for j in order:
            learner.load_state_dict(base)
            tested = rollout(snapshot, history, candidates[j], learner, runner.features,
                             runner.scorer, check, case=f"observation:{i}")
            transition = {k: tested[k] for k in ("next_feature", "reward", "discount")}
            transition.update(id=f"branch:{i}:{j}", feature=feature, action=candidates[j],
                arrival=runner.s["n"], **{"return": torch.tensor(tested["observed_return"] / 10)})
            for _ in range(learner.recipe.rounds):
                learner.fit([transition, *background], runner.s["n"]+1, check)
            after_gap, after_actor = weights()
            results.append({"case_id": f"{group}-{i+1}", "candidate": str(j), "ordinary": j == 0,
                "predicted_variance_reduction": float(local.v[j]),
                "gap_error_reduction": (gap-truth)**2 - (after_gap-truth)**2,
                "predicted_knowledge_gain": float(local.c[j]),
                "preferred_return_gain": reference[int(after_gap < 0)] - before_return,
                "actor_log_density_change": ((after_actor-actor) * (1 if truth >= 0 else -1)),
                "observed_return": tested["observed_return"],
                "critic_swap": bool((actions.q1[probe[0]] < actions.q2[probe[0]])
                                    != (actions.q1[probe[1]] < actions.q2[probe[1]])),
                "note": f'Moved {tested["movement_m"]:.2f} m; {tested["new_contact_onsets"]} new contacts'})
        learner.load_state_dict(base)
        runner.features.clear()
        state["rows"].extend(results)
        state["cursor"] += 1
        store.checkpoint(state, progress={"n": state["cursor"], "total": len(cases)})
        check()
    return {"branches": state["rows"], "cases": len(cases), "learner_admission": False}
