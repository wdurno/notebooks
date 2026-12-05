"""Nested fixed-dataset KL fitting; repeated exposures are never new data."""

import copy
import math
import time

import torch
from torch.nn import functional as F

from numerical_experiment.picar_coaching.initialization import representation_parameters, restore_representation
from numerical_experiment.picar_initialization_repair.numerics import _digest
from numerical_experiment.picar_head_awac.model import Heads
from numerical_experiment.picar_head_rank.numerics import _initial_factor, block_diagnostics, _actor_rows
from .config import seed
from .learner import Learner


def batches(records, order=None, size=64):
    ordered = records if order is None else [records[i] for i in order]
    for start in range(0, len(ordered), size):
        groups = {}
        indices = ordered[start:start+size]
        for record in indices:
            groups.setdefault((len(record["rows"]), tuple(record["grid"])), []).append(record)
        yield len(indices), list(groups.values())


def predict(model, rows, tensors):
    history = {"executed_actions": torch.cat([r["controls"] for r in rows]),
               "elapsed": torch.cat([r["elapsed"] for r in rows]), "visual_grid": rows[0]["grid"]}
    features = torch.cat([tensors.semantic(r) for r in rows])
    mean = model._run(history, features)[0]["action_mean"]
    return torch.cat((mean, mean.new_zeros((len(rows), 1))), -1).log_softmax(-1)


@torch.no_grad()
def assess(model, records, tensors):
    training = model.training
    model.eval()
    metrics = []
    for _, groups in batches(records):
        for rows in groups:
            logp = predict(model, rows, tensors)
            q = torch.stack([r["teacher_probabilities"].reshape(8) for r in rows]).to(logp)
            kl = F.kl_div(logp, q, reduction="none").sum(-1)
            error = math.radians(25)*((logp.exp()[:, 1]-logp.exp()[:, 0])-(q[:, 1]-q[:, 0]))
            for i, record in enumerate(rows):
                metrics.append((int(q[i].argmax()), bool(q[i].argmax()==logp[i].argmax()),
                                float(kl[i]), float(error[i]), record["guided"]))
    def mean(values):
        return sum(values)/len(values) if values else None
    def group(rows):
        mse = mean([r[3]**2 for r in rows])
        return {"count": len(rows), "agreement": mean([r[1] for r in rows]),
                "kl": mean([r[2] for r in rows]), "steering_error_mean": mean([r[3] for r in rows]),
                "steering_rmse": math.sqrt(mse) if mse is not None else None}
    result = group(metrics)
    balanced = []
    for code, name in ((0, "left"), (1, "right"), (2, "straight")):
        values = group([r for r in metrics if r[0] == code])
        result.update({name+"_"+k: v for k, v in values.items()})
        if values["steering_rmse"] is not None:
            balanced.append(values["steering_rmse"]**2)
    result["direction_balanced_rmse"] = math.sqrt(mean(balanced)) if balanced else None
    for flag, name in ((True, "guided"), (False, "unguided")):
        result.update({name+"_"+k: v for k, v in group([r for r in metrics if r[4] == flag]).items()})
    model.train(training)
    model.encoder.eval()
    return result


def distill(model, records, tensors, store, check, *, max_epochs=240):
    train, valid = ([r for r in records if r["validation"] == flag] for flag in (False, True))
    if not train or not valid:
        raise ValueError("training and held-out episodes are required")
    protocol = {"max_epochs": max_epochs, "min_epochs": 60, "patience": 40,
                "lr": .0001, "batch_size": 64, "clip_norm": 5., "scheduler_patience": 10,
                "scheduler_factor": .5, "min_lr": 1e-6, "objective": "equal_unique_history_forward_KL"}
    identity = {"protocol": protocol, "pristine": _digest(representation_parameters(model)),
                "ids": [r["id"] for r in records], "features": _digest(records)}
    parameters = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("encoder."))
        if parameter.requires_grad:
            parameters.append(parameter)
    optimizer = torch.optim.Adam(parameters, lr=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=10, min_lr=1e-6)
    state = store.load_checkpoint(trusted=True)
    if state:
        if state["identity"] != identity:
            raise ValueError("fit identity changed on resume")
        restore_representation(model, state["parameters"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    else:
        state = {"identity": identity, "epoch": 0, "cursor": 0, "curves": [], "best": {},
                 "steps": 0, "exposures": 0, "clipped": 0, "seconds": 0., "done": False}
    began, prior = time.monotonic(), state["seconds"]

    def save():
        state.update(parameters=representation_parameters(model), optimizer=copy.deepcopy(optimizer.state_dict()),
                     scheduler=copy.deepcopy(scheduler.state_dict()), seconds=prior+time.monotonic()-began)
        store.checkpoint(state, progress={"stage": "stationary KL fitting", "epoch": state["epoch"],
            "cursor": state["cursor"], "total": max_epochs, "exposures": state["exposures"],
            "train_count": len(train), "validation_count": len(valid), "curves": state["curves"]})
        check()

    def curve():
        row = {"epoch": state["epoch"], "exposures": state["exposures"],
               "learning_rate": optimizer.param_groups[0]["lr"]}
        for label, rows in (("train", train), ("validation", valid)):
            row.update({label+"_"+k: v for k, v in assess(model, rows, tensors).items()})
        state["curves"].append(row)
        for label, field in (("kl", "validation_kl"), ("steering", "validation_direction_balanced_rmse")):
            old = state["best"].get(label)
            primary = (row[field], row["validation_direction_balanced_rmse"], row["epoch"])
            previous = (old["value"], old["curve"]["validation_direction_balanced_rmse"], old["epoch"]) if old else None
            if previous is None or primary < previous:
                state["best"][label] = {"epoch": state["epoch"], "value": row[field],
                    "curve": copy.deepcopy(row), "parameters": representation_parameters(model)}
        scheduler.step(row["validation_kl"])

    if not state["curves"]:
        curve()
        save()
    model.train()
    model.encoder.eval()
    while not state["done"]:
        if state["epoch"] >= max_epochs or (state["epoch"] >= 60 and
                state["epoch"]-state["best"]["kl"]["epoch"] >= 40):
            state["done"] = True
            save()
            break
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed(f"order:{state['epoch']}"))).tolist()
        remaining = order[state["cursor"]:]
        for count, groups in batches(train, remaining):
            optimizer.zero_grad(set_to_none=True)
            for rows in groups:
                logp = predict(model, rows, tensors)
                q = torch.stack([r["teacher_probabilities"].reshape(8) for r in rows]).to(logp)
                loss = F.kl_div(logp, q, reduction="sum") / count
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite distillation loss")
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in parameters):
                raise FloatingPointError("nonfinite fitted parameter")
            state["clipped"] += int(float(norm) > 5)
            state["steps"] += 1
            state["exposures"] += count
            state["cursor"] += count
            save()
        state.update(epoch=state["epoch"]+1, cursor=0)
        curve()
        save()
    model.eval().requires_grad_(False)
    selected = state["best"]["kl"]
    return {"curves": state["curves"], "train_count": len(train), "validation_count": len(valid),
            "train_episodes": len({r["episode_id"] for r in train}),
            "validation_episodes": len({r["episode_id"] for r in valid}),
            "selected_epoch": selected["epoch"], "selected_curve": selected["curve"],
            "candidates": {k: {"epoch": v["epoch"], "value": v["value"]} for k, v in state["best"].items()},
            "protocol": protocol, "seconds": state["seconds"], "steps": state["steps"],
            "exposures": state["exposures"], "clipping_fraction": state["clipped"]/max(1, state["steps"]),
            "hidden_size": 128, "initial_pi_used": False}


def fit_critics(prepared, store, check):
    from numerical_experiment.picar_spatial_student.numerics import fit_critics as inherited
    value = {**prepared, "source_parameters": {
        "action_head.ltm.weight": prepared["source_parameters"]["action_head.weight"],
        "action_head.ltm.bias": prepared["source_parameters"]["action_head.bias"]}}
    return inherited(value, store, check, 128)


def initial_fisher(fitted, records, recipe, store, check):
    heads = Heads(hidden=128, seed=seed("heads"))
    heads.load_state_dict(fitted["selected_heads"])
    learner = Learner(heads, recipe, seed("initial_fisher"), "td_fd")
    state = store.load_checkpoint(trusted=True) or {"cursor": 0, "diagonal_sum": torch.zeros(len(learner.ltm))}
    if "learner" in state:
        learner.load_state_dict(state["learner"])
    while state["cursor"] < len(records):
        i = state["cursor"]
        factor = _initial_factor(learner, records[i])
        learner.archive.update(factor, alpha=i/(i+1), beta=1/(i+1))
        state["diagonal_sum"] += factor.square().sum(1)
        state["cursor"] += 1
        state["learner"] = learner.state_dict()
        if state["cursor"] % 16 == 0 or state["cursor"] == len(records):
            store.checkpoint(state, progress={"stage": "equal-weight rank64 Fisher", "n": state["cursor"], "total": len(records)})
            check()
    error = (learner.archive.diagonal-state["diagonal_sum"]/len(records)).norm()/(state["diagonal_sum"].norm()/len(records)).clamp_min(1e-12)
    return {"cursor": len(records), "raw_sum_count": len(records), "initial_pi_used": False,
            "archive": learner.archive.diagnostics(), "diagonal_relative_error": float(error),
            "allocation": block_diagnostics(learner.archive, _actor_rows(learner)), "hidden_size": 128}
