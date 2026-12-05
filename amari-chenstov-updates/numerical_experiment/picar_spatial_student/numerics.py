"""Equal-history offline fitting and fresh width-aware critic/Fisher initialization."""

import copy
import math
import time

import torch
from torch.nn import functional as F

from numerical_experiment.picar_coaching.initialization import representation_parameters, restore_representation
from numerical_experiment.picar_initialization_repair.numerics import _digest, _unique_records, _rng_state, _restore_rng
from numerical_experiment.picar_head_awac.model import Heads
from numerical_experiment.picar_head_awac.learner import Learner, batch
from numerical_experiment.picar_head_rank.numerics import _initial_factor, block_diagnostics, _actor_rows
from src.robotics.actions import ACTION_NAMES, Calibration
from .config import seed


def grouped(records, batch_size=64):
    for start in range(0, len(records), batch_size):
        chunk = records[start:start+batch_size]
        groups = {}
        for record in chunk:
            groups.setdefault(record["semantic"].shape[1], []).append(record)
        for rows in groups.values():
            yield rows


def predictions(model, rows):
    history = {"executed_actions": torch.cat([r["controls"] for r in rows]),
               "elapsed": torch.cat([r["elapsed"] for r in rows])}
    output = model._run(history, torch.cat([r["semantic"] for r in rows]))[0]["action_mean"]
    return torch.cat((output, output.new_zeros((len(rows), 1))), -1).log_softmax(-1)


def assess(model, records):
    values, matches, squared, targets, guided = [], [], [], [], []
    calibration = Calibration()
    physical = torch.tensor([[calibration.map_distribution([float(i == j) for i in range(8)]).steering_rad]
                             for j in range(8)])
    with torch.no_grad():
        for rows in grouped(records):
            logp = predictions(model, rows)
            q = torch.stack([r["teacher_probabilities"].reshape(8) for r in rows]).to(logp)
            values.extend(F.kl_div(logp, q, reduction="none").sum(-1).tolist())
            targets.extend(q.argmax(-1).tolist())
            matches.extend((q.argmax(-1) == logp.argmax(-1)).tolist())
            error = (logp.exp() - q) @ physical.to(logp)
            squared.extend(error[:, 0].square().tolist())
            guided.extend(bool(r.get("guided", False)) for r in rows)
    def mean(x):
        return sum(x)/len(x) if x else None
    result = {"count": len(records), "kl": mean(values), "agreement": mean(matches),
              "steering_rmse": math.sqrt(mean(squared)) if squared else None}
    group_mse = []
    for code, name in enumerate(ACTION_NAMES):
        ids = [i for i, target in enumerate(targets) if target == code]
        result[name+"_count"] = len(ids)
    for code, name in ((0, "left"), (1, "right"), (2, "straight")):
        ids = [i for i, target in enumerate(targets) if target == code]
        result[name+"_count"] = len(ids)
        result[name+"_agreement"] = mean([matches[i] for i in ids])
        result[name+"_kl"] = mean([values[i] for i in ids])
        mse = mean([squared[i] for i in ids])
        result[name+"_steering_rmse"] = math.sqrt(mse) if mse is not None else None
        if mse is not None:
            group_mse.append(mse)
    result["direction_balanced_rmse"] = math.sqrt(mean(group_mse)) if group_mse else None
    for wanted, name in ((True, "guided"), (False, "unguided")):
        ids = [i for i, value in enumerate(guided) if value == wanted]
        result[name+"_count"] = len(ids)
        result[name+"_kl"] = mean([values[i] for i in ids])
    return result


def distill(model, records, store, check, *, max_epochs=240):
    records, digests = _unique_records(records)
    train = [r for r in records if not r["validation"]]
    valid = [r for r in records if r["validation"]]
    pristine = representation_parameters(model)
    protocol = {"max_epochs": max_epochs, "min_epochs": 60, "patience": 40,
                "lr": .0001, "batch_size": 64, "clip_norm": 5.,
                "scheduler_patience": 10, "scheduler_factor": .5, "min_lr": 1e-6,
                "objective": "equal_unique_history_forward_KL", "order_seed": seed("fit_order")}
    identity = {"protocol": protocol, "data": digests, "pristine": _digest(pristine),
                "hidden_size": model.hidden_size}
    model.requires_grad_(False).eval()
    parameters = [p for name, p in model.named_parameters()
                  if name.startswith(("fusion.", "projection.", "recurrent.", "action_head.")) and ".ltm." in name]
    for p in parameters:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(parameters, lr=protocol["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=10, min_lr=1e-6)
    state = store.load_checkpoint(trusted=True)
    if state is not None:
        if state["identity"] != identity:
            raise ValueError("matched fitting resume identity changed")
        restore_representation(model, state["parameters"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        _restore_rng(state["rng"])
    else:
        state = {"identity": identity, "epoch": 0, "cursor": 0, "order": None,
                 "curves": [], "best": {}, "steps": 0, "exposures": 0,
                 "clipped": 0, "seconds": 0., "done": False}
    began, previous = time.monotonic(), state["seconds"]

    def save():
        state.update(parameters=representation_parameters(model), optimizer=copy.deepcopy(optimizer.state_dict()),
                     scheduler=copy.deepcopy(scheduler.state_dict()), rng=_rng_state(),
                     seconds=previous+time.monotonic()-began)
        store.checkpoint(state, progress={"stage": "matched spatial distillation", "epoch": state["epoch"],
            "total": max_epochs, "cursor": state["cursor"], "curves": state["curves"],
            "exposures": state["exposures"], "hidden_size": model.hidden_size})
        check()

    def curve():
        row = {"epoch": state["epoch"], "exposures": state["exposures"],
               "learning_rate": optimizer.param_groups[0]["lr"]}
        for name, rows in (("train", train), ("validation", valid)):
            row.update({name+"_"+k: v for k, v in assess(model, rows).items()})
        state["curves"].append(row)
        for key, metric in (("kl", "validation_kl"), ("steering", "validation_direction_balanced_rmse")):
            if metric not in row or row[metric] is None:
                continue
            if key not in state["best"] or row[metric] < state["best"][key]["value"]:
                state["best"][key] = {"epoch": state["epoch"], "value": row[metric],
                    "parameters": representation_parameters(model), "curve": copy.deepcopy(row)}
        scheduler.step(row["validation_kl"])

    if not state["curves"]:
        curve()
        save()
    while not state["done"]:
        if state["epoch"] >= max_epochs or (state["epoch"] >= 60 and
                state["epoch"] - state["best"]["kl"]["epoch"] >= 40):
            state["done"] = True
            save()
            break
        if state["order"] is None:
            generator = torch.Generator().manual_seed(seed(f"fit_order:{state['epoch']}"))
            state["order"] = torch.randperm(len(train), generator=generator).tolist()
        while state["cursor"] < len(train):
            indices = state["order"][state["cursor"]:state["cursor"]+64]
            optimizer.zero_grad(set_to_none=True)
            for rows in grouped([train[i] for i in indices]):
                logp = predictions(model, rows)
                q = torch.stack([r["teacher_probabilities"].reshape(8) for r in rows]).to(logp)
                loss = F.kl_div(logp, q, reduction="sum") / len(indices)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite distillation loss")
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            state["clipped"] += int(float(norm) > 5.)
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in parameters):
                raise FloatingPointError("nonfinite spatial student")
            state["cursor"] += len(indices)
            state["steps"] += 1
            state["exposures"] += len(indices)
            # A minibatch is the recovery transaction, never a new observation.
            save()
        state.update(epoch=state["epoch"]+1, cursor=0, order=None)
        curve()
        save()
    model.requires_grad_(False)
    return {"curves": state["curves"], "candidates": {key: {"epoch": value["epoch"], "value": value["value"]}
            for key, value in state["best"].items()}, "train_count": len(train), "validation_count": len(valid),
            "exposures": state["exposures"], "steps": state["steps"], "seconds": state["seconds"],
            "clipping_fraction": state["clipped"]/max(1, state["steps"]), "protocol": protocol,
            "initial_pi_used": False, "hidden_size": model.hidden_size}


def fit_critics(prepared, store, check, hidden_size):
    heads = Heads(hidden=hidden_size, seed=seed("heads"))
    source = prepared["source_parameters"]
    with torch.no_grad():
        heads.actor.ltm.weight.copy_(source["action_head.ltm.weight"])
        heads.actor.ltm.bias.copy_(source["action_head.ltm.bias"])
    actor = {k: v.clone() for k, v in heads.state_dict().items() if k.startswith("actor.")}
    optimizer = torch.optim.Adam([p for n, p in heads.named_parameters() if n.startswith("q") and ".ltm." in n], lr=.003)
    state = store.load_checkpoint(trusted=True) or {"epoch": 0, "curves": [], "best": None}
    if state.get("heads"):
        heads.load_state_dict(state["heads"])
        optimizer.load_state_dict(state["optimizer"])
    train, valid = batch(prepared["train"], "cpu"), batch(prepared["validation"], "cpu")
    while state["epoch"] < 160:
        optimizer.zero_grad()
        output = heads(train["feature"], train["action"])
        loss = sum((output[k]-train["return"]).square().mean() for k in ("q1", "q2"))/2
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            output = heads(valid["feature"], valid["action"])
            value = float(sum((output[k]-valid["return"]).square().mean() for k in ("q1", "q2"))/2)
        state["epoch"] += 1
        state["curves"].append({"epoch": state["epoch"], "train_mse": float(loss.detach()), "validation_mse": value})
        if state["best"] is None or value < state["best"]["value"]:
            state["best"] = {"epoch": state["epoch"], "value": value, "heads": copy.deepcopy(heads.state_dict())}
        state.update(heads=copy.deepcopy(heads.state_dict()), optimizer=optimizer.state_dict(),
                     selected_heads=state["best"]["heads"])
        store.checkpoint(state, progress={"stage": "fresh critic initialization", "epoch": state["epoch"], "total": 160})
        check()
        if state["epoch"] >= 60 and state["epoch"]-state["best"]["epoch"] >= 30:
            break
    if any(not torch.equal(state["selected_heads"][k], v) for k, v in actor.items()):
        raise ValueError("critic fit changed actor")
    return {"curves": state["curves"], "actor_preserved": True, "hidden_size": hidden_size}


def initial_fisher(fitted, records, recipe, store, check, hidden_size):
    heads = Heads(hidden=hidden_size, seed=seed("heads"))
    heads.load_state_dict(fitted["selected_heads"])
    learner = Learner(heads, recipe, seed("initial_fisher"), "td_fd")
    state = store.load_checkpoint(trusted=True) or {"cursor": 0,
        "diagonal_sum": torch.zeros(len(learner.ltm)), "factor_chunks": []}
    if "learner" in state:
        learner.load_state_dict(state["learner"])
    while state["cursor"] < len(records):
        i = state["cursor"]
        factor = _initial_factor(learner, records[i])
        state["diagonal_sum"] += factor.square().sum(1)
        state["factor_chunks"].append(factor.cpu())
        learner.archive.update(factor, alpha=i/(i+1), beta=1/(i+1))
        state["cursor"] += 1
        # Commit each observation: no replay of uncommitted Fisher insertions.
        state["learner"] = learner.state_dict()
        if state["cursor"] % 16 == 0 or state["cursor"] == len(records):
            store.checkpoint(state, progress={"stage": "equal-weight rank64 Fisher", "n": state["cursor"], "total": len(records)})
            check()
    state.update(training_ids=[r["id"] for r in records], raw_sum_count=len(records), initial_pi_used=False)
    store.checkpoint(state)
    relative = (learner.archive.diagonal-state["diagonal_sum"]/len(records)).norm() / (state["diagonal_sum"].norm()/len(records)).clamp_min(1e-12)
    return {"cursor": len(records), "raw_sum_count": len(records), "initial_pi_used": False,
            "archive": learner.archive.diagnostics(), "allocation": block_diagnostics(learner.archive, _actor_rows(learner)),
            "diagonal_relative_error": float(relative), "hidden_size": hidden_size}
