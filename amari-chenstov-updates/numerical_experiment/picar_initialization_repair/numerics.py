"""Fix7 function-preserving STM retirement and warm-started CPU distillation.

The offline objective is mean KL(q || p), not the AWAC joint likelihood used
by the separate critic/Fisher handoff. Seven saved actor outputs plus a zero
reference logit define the original eight-action categorical distribution.
The caller supplies verified incumbent copies, fixed features/targets, an
immutable-run store, and a stop/budget callback called after durable saves.
"""

import copy
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from numerical_experiment.picar.models import LowRankBank, ParallelAdapterLinear, STMLinear
from numerical_experiment.picar_coaching.initialization import (
    representation_parameters, restore_representation,
)
from src.robotics.actions import ACTION_NAMES, Calibration
from src.seeding import derive_component_seed
from numerical_experiment.picar_head_rank.reuse import receipt, verify_file


SCHEMA_VERSION = 1
MAX_DISTILLATION_BYTES = 512 * 1024 * 1024
_FIELDS = ("id", "episode_id", "validation", "origin", "semantic", "controls",
           "elapsed", "teacher_probabilities")


def load_distillation(path):
    """Long fits retain all epoch states; bound and verify before weights-only load."""
    path = Path(path)
    identity = receipt(path)
    if json.loads((path / "summary.json").read_text()).get("operation") != "distillation":
        raise ValueError("extended reader requires a distillation unit")
    if identity["state"]["bytes"] > MAX_DISTILLATION_BYTES:
        raise ValueError("distillation checkpoint exceeds read bound")
    file = path / "transactions" / identity["commit_id"] / "state.pt"
    verify_file(file, identity["state"])
    return torch.load(io.BytesIO(file.read_bytes()), map_location="cpu", weights_only=True)


def numerical_tolerances(dtype):
    """Fixed, dtype-aware tolerances, declared before checking merge parity."""
    tolerance = {torch.float64: 1e-10, torch.float32: 2e-5,
                 torch.float16: 5e-3, torch.bfloat16: 5e-2}.get(dtype)
    if tolerance is None:
        raise ValueError(f"unsupported merge dtype: {dtype}")
    return {"atol": tolerance, "rtol": tolerance}


def _stm_banks(model):
    return [(name, module) for name, module in model.named_modules()
            if isinstance(module, LowRankBank) and
            (name.endswith(".stm") or name == "stm")]


def _bank_factors(bank):
    return tuple(value.detach().cpu() for value in (bank.A, bank.B, bank.scale))


def _neutral_bank(bank):
    # Frozen Qwen banks may live on CUDA while the offline representation is on
    # CPU. Inspect small factors on CPU; never materialize a neutral dense map.
    a, b, scale = _bank_factors(bank)
    if any(not torch.isfinite(value).all() for value in (a, b, scale)):
        raise ValueError("nonfinite STM factors")
    return not torch.count_nonzero(b) or not torch.count_nonzero(a) or not torch.count_nonzero(scale * (b @ a))


def _bank_weight_cpu(bank):
    a, b, scale = _bank_factors(bank)
    return scale * (b @ a)


def _assert_neutral(model):
    for name, bank in _stm_banks(model):
        if not _neutral_bank(bank):
            raise ValueError(f"active STM contribution must be merged before fitting: {name}")


def _merged_factors(ltm, stm):
    # QR/SVD works on rank-sized cores, without changing frozen base/role banks.
    la, lb, ls = _bank_factors(ltm)
    sa, sb, ss = _bank_factors(stm)
    left = torch.cat((lb.double() * ls.double(), sb.double() * ss.double()), dim=1)
    right = torch.cat((la.double(), sa.double()), dim=0)
    ql, rl = torch.linalg.qr(left, mode="reduced")
    qr, rr = torch.linalg.qr(right.T, mode="reduced")
    u, singular, vh = torch.linalg.svd(rl @ rr.T, full_matrices=False)
    threshold = torch.finfo(ltm.A.dtype).eps * max(rl.shape + rr.shape) * float(singular.max())
    if int((singular > threshold).sum()) > ltm.rank:
        raise ValueError("active transformer STM cannot fit in existing LTM rank without function loss")
    count = min(ltm.rank, len(singular))
    a, b = torch.zeros_like(la), torch.zeros_like(lb)
    a[:count] = (vh[:count] @ qr.T).to(a)
    b[:, :count] = ((ql @ u[:, :count]) * singular[:count] / ls.double()).to(b)
    return a, b


@torch.no_grad()
def merge_stm(model):
    """Merge additive STM into LTM on a candidate copy; never truncate rank.

    Dense projection, recurrent and both readout maps are supported. A frozen
    transformer bank can merge only when the sum fits its *existing* LTM rank;
    otherwise fail before changing any tensor. A stays intact and B is zeroed,
    so future online STM gradients remain live. Returns a JSON-friendly receipt.
    Use capture_merge_outputs/verify_merge_equivalence on causal histories too.
    """
    proposals, rows, covered = [], [], set()
    for name, bank in _stm_banks(model):
        if any(not torch.isfinite(value).all() for value in _bank_factors(bank)):
            raise ValueError(f"nonfinite adapter merge: {name}")
    for name, module in model.named_modules():
        if isinstance(module, STMLinear):
            bank, ltm = module.stm, module.ltm
            if any(p.device.type != "cpu" for p in (ltm.weight, bank.A, bank.B)):
                raise ValueError("Fix7 dense adapter merge requires CPU parameters")
            delta = bank.effective_weight().to(ltm.weight)
            old = ltm.weight.detach() + delta
            updates = [(ltm.weight, old.clone())]
            bank_name = name + ".stm"
        elif isinstance(module, ParallelAdapterLinear):
            bank, ltm = module.banks["stm"], module.banks["ltm"]
            bank_name = name + ".banks.stm"
            if _neutral_bank(bank):
                covered.add(bank_name)
                rows.append({"name": name, "active": False, "max_weight_error": 0.,
                             "device": str(bank.A.device), "untouched": True,
                             "tolerances": numerical_tolerances(ltm.A.dtype)})
                continue
            a, b = _merged_factors(ltm, bank)
            old = _bank_weight_cpu(ltm) + _bank_weight_cpu(bank)
            updates = [(ltm.A, a), (ltm.B, b)]
        else:
            continue
        covered.add(bank_name)
        if not torch.isfinite(old).all():
            raise ValueError(f"nonfinite adapter merge: {name}")
        new = updates[0][1] if isinstance(module, STMLinear) else ltm.scale.detach().cpu() * (b @ a)
        tolerance = numerical_tolerances(new.dtype)
        if not torch.allclose(old, new, **tolerance):
            raise ValueError(f"function-preserving STM merge failed: {name}")
        rows.append({"name": name, "active": not _neutral_bank(bank), "device": str(bank.A.device),
                     "stm_weight_norm": float(_bank_weight_cpu(bank).double().norm()),
                     "max_weight_error": float((old - new).abs().max()),
                     "tolerances": tolerance})
        proposals.append((updates, bank))
    if {name for name, _ in _stm_banks(model)} - covered:
        raise ValueError("unsupported STM module; refusing a partial merge")
    for updates, bank in proposals:
        for parameter, value in updates:
            parameter.copy_(value)
        bank.B.zero_()
    for _, bank in _stm_banks(model):
        bank.requires_grad_(False)
    _assert_neutral(model)
    if hasattr(model, "mark_published"):
        model.mark_published()
    return {"schema_version": SCHEMA_VERSION, "modules": rows, "stm_neutral": True,
            "a_factors_preserved": True, "forward_verification_required": True}


def _output(model, record):
    history = {"executed_actions": record["controls"].detach(), "elapsed": record["elapsed"].detach()}
    return model._run(history, record["semantic"].detach())


def _log_probabilities(output):
    mean = output["action_mean"]
    if mean.shape != (1, 7):
        raise ValueError("expected seven original actor outputs for one history")
    return torch.cat((mean, mean.new_zeros((1, 1))), dim=-1).log_softmax(-1)


@torch.no_grad()
def capture_merge_outputs(model, records):
    """Snapshot cached-feature forwards, recurrence and mapped SI controls."""
    result = []
    for record in records:
        output, (h, c) = _output(model, record)
        probabilities = _log_probabilities(output).exp()[0]
        control = Calibration().map_distribution(probabilities.tolist())
        result.append({"id": record["id"], **{k: v.detach().cpu().clone() for k, v in
            {**output, "h": h, "c": c, "probabilities": probabilities}.items()},
            "mapped_controls": torch.tensor([control.pan_rad, control.tilt_rad,
                control.steering_rad, control.drive_mps], dtype=probabilities.dtype)})
    return result


def verify_merge_equivalence(model, records, before, *, atol=None, rtol=None):
    """Require full output parity; raise on failure and report maximum errors."""
    after = capture_merge_outputs(model, records)
    if not after or [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("merge verification histories are empty or differ")
    errors, tolerances = {}, {}
    for old, new in zip(before, after):
        for key in new.keys() - {"id"}:
            tolerance = numerical_tolerances(old[key].dtype)
            tolerance.update({k: v for k, v in {"atol": atol, "rtol": rtol}.items() if v is not None})
            if not torch.allclose(old[key], new[key], **tolerance):
                raise ValueError(f"STM merge forward parity failed: {old['id']} {key}")
            errors[key] = max(errors.get(key, 0.), float((old[key] - new[key]).abs().max()))
            tolerances[key] = tolerance
    return {"passed": True, "count": len(after), "max_errors": errors, "tolerances": tolerances}


def _digest(value):
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous()
            digest.update(f"tensor:{item.dtype}:{tuple(item.shape)}:".encode())
            digest.update(item.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                add(key)
                add(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f"sequence:{len(item)}:".encode())
            for entry in item:
                add(entry)
        else:
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode() + b"\0")

    add(value)
    return digest.hexdigest()


def _unique_records(records):
    unique, fingerprints, episodes = [], {}, {}
    for record in records:
        if any(key not in record for key in _FIELDS):
            raise ValueError("distillation record is missing fixed fields")
        if (not isinstance(record["id"], str) or not record["id"] or
                not isinstance(record["episode_id"], str) or not record["episode_id"]):
            raise ValueError("history and episode IDs must be nonempty strings")
        if record["origin"] not in {"original", "new"} or type(record["validation"]) is not bool:
            raise ValueError("invalid history origin or recorded validation label")
        label = (record["validation"], record["origin"])
        if record["episode_id"] in episodes and episodes[record["episode_id"]] != label:
            raise ValueError("episode split/origin leakage")
        episodes[record["episode_id"]] = label
        semantic, controls, elapsed = (record[k] for k in ("semantic", "controls", "elapsed"))
        if (semantic.ndim != 3 or semantic.shape[0] != 1 or semantic.shape[1] < 1 or
                controls.shape != (*semantic.shape[:2], 4) or elapsed.shape != (*semantic.shape[:2], 1)):
            raise ValueError("misaligned semantic/control/elapsed history")
        q = record["teacher_probabilities"]
        if q.numel() != 8 or q.ndim not in (1, 2) or (q.ndim == 2 and q.shape != (1, 8)):
            raise ValueError("expected eight recorded teacher probabilities")
        if any(not x.is_floating_point() or not torch.isfinite(x).all()
               for x in (semantic, controls, elapsed, q)):
            raise ValueError("nonfinite or nonfloating fixed history/target")
        if (q < 0).any() or not math.isclose(float(q.detach().double().sum()), 1., abs_tol=1e-6, rel_tol=0):
            raise ValueError("invalid teacher probability distribution")
        fingerprint = _digest({key: record[key] for key in _FIELDS})
        if record["id"] in fingerprints:
            if fingerprints[record["id"]] != fingerprint:
                raise ValueError("conflicting duplicate observation ID")
            continue
        fingerprints[record["id"]] = fingerprint
        unique.append(record)
    if not any(r["validation"] for r in unique) or all(r["validation"] for r in unique):
        raise ValueError("whole-episode train/validation records required")
    return unique, fingerprints


def _rng_state():
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    numpy = {"schema_version": 1, "algorithm": algorithm, "dtype": "uint32",
             "keys": torch.from_numpy(keys.astype(np.int64)), "position": int(position),
             "has_gauss": int(has_gauss), "cached_gaussian": float(cached_gaussian)}
    return {"python": random.getstate(), "numpy": numpy,
            "torch": torch.get_rng_state().clone()}


def _restore_rng(state):
    random.setstate(state["python"])
    numpy = state["numpy"]
    if numpy["schema_version"] != 1 or numpy["dtype"] != "uint32":
        raise ValueError("incompatible NumPy RNG encoding")
    np.random.set_state((numpy["algorithm"], numpy["keys"].cpu().numpy().astype(np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch"])


def _assessment(model, records):
    groups = {name: [] for name in ("left", "right", "straight", "stop", "other")}
    values, matches = [], []
    with torch.no_grad():
        for record in records:
            logp = _log_probabilities(_output(model, record)[0])
            q = record["teacher_probabilities"].detach().reshape(1, 8).to(logp)
            value = float(F.kl_div(logp, q, reduction="batchmean"))
            if not math.isfinite(value):
                raise FloatingPointError("nonfinite distillation assessment")
            choice, predicted = int(q.argmax()), int(logp.argmax())
            values.append(value)
            matches.append(predicted == choice)
            direction = {0: "left", 1: "right", 2: "straight", 7: "stop"}.get(choice, "other")
            groups[direction].append((value, predicted == choice))
    mean = lambda values: sum(values) / len(values) if values else None
    result = {"count": len(records), "kl": mean(values), "agreement": mean(matches)}
    turns = groups["left"] + groups["right"]
    result.update(turn_count=len(turns), turn_kl=mean([v for v, _ in turns]),
                  turn_agreement=mean([m for _, m in turns]))
    for name, pairs in groups.items():
        result.update({name + "_count": len(pairs), name + "_kl": mean([v for v, _ in pairs]),
                       name + "_agreement": mean([m for _, m in pairs])})
    # All eight actions remain visible, including backward and camera choices.
    for choice, name in enumerate(ACTION_NAMES):
        result[name + "_count"] = sum(int(r["teacher_probabilities"].argmax()) == choice for r in records)
    return result


def distill(model, records, pristine, store, check, *, max_epochs=12,
            learning_rate=.001, batch_size=16, seed=0, min_epochs=6, patience=4):
    """Fit equal-weight unique histories; return summary and save selection.

    Only projection/recurrent/action-head LTM trains. Recorded episode splits and
    teacher targets are never recomputed. Every epoch (including zero) retains
    parameters, Adam and RNG in ``epoch_checkpoints``; ``parameters`` always means
    the latest trajectory state, while ``selected_parameters`` is the best KL
    anchor. Resume requires identical data, pristine state and fitting protocol.
    Change optimizer settings/allocation only in a separately versioned fit unit.
    """
    if type(max_epochs) is not int or max_epochs < 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("invalid epoch allocation or minibatch size")
    if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(min_epochs) is not int or min_epochs < 0 or type(patience) is not int or patience < 1:
        raise ValueError("invalid minimum fitting allocation or validation patience")
    records, fingerprints = _unique_records(records)
    train = [r for r in records if not r["validation"]]
    valid = [r for r in records if r["validation"]]
    identity = {"schema_version": SCHEMA_VERSION, "records": fingerprints,
                "order": [r["id"] for r in records], "pristine": _digest(pristine),
                "normalization": getattr(model, "provenance", None),
                "buffers": _digest({n: v for n, v in model.named_buffers() if not n.startswith("encoder.")}),
                "protocol": {"max_epochs": max_epochs, "learning_rate": learning_rate,
                             "batch_size": batch_size, "min_epochs": min_epochs, "patience": patience,
                             "objective": "equal_unique_history_mean_KL", "seed": seed}}
    state = store.load_checkpoint(trusted=True)
    if state is not None and state.get("identity") != identity:
        raise ValueError("distillation resume identity differs; use a new versioned fit")
    restore_representation(model, pristine)
    _assert_neutral(model)
    neutral = {n: v for n, v in pristine.items() if ".stm." in n}
    model.requires_grad_(False).eval()
    parameters, trainable = [], []
    for name, parameter in model.named_parameters():
        if name.startswith(("projection.", "recurrent.", "action_head.")) and ".ltm." in name:
            if parameter.device.type != "cpu":
                raise ValueError("Fix7 distillation requires CPU parameters")
            parameter.requires_grad_(True)
            parameters.append(parameter)
            trainable.append(name)
    if not parameters:
        raise ValueError("no projector/recurrent/action-head LTM parameters")
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    seeds = {name: derive_component_seed(seed, "picar.fix7." + name)
             for name in ("distillation_order", "distillation_global")}
    if state is None:
        random.seed(seeds["distillation_global"])
        np.random.seed(seeds["distillation_global"] % 2 ** 32)
        torch.random.default_generator.manual_seed(seeds["distillation_global"])
        state = {"identity": identity, "epoch": 0, "cursor": 0, "order": None,
                 "curves": [], "epoch_checkpoints": [], "best": None, "steps": 0,
                 "exposures": 0, "original_exposures": 0, "new_exposures": 0,
                 "seconds": 0., "seeds": seeds, "trainable_parameters": trainable,
                 "order_rng": torch.Generator().manual_seed(seeds["distillation_order"]).get_state(),
                 "done": False}
    else:
        restore_representation(model, state["parameters"])
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(state["rng"])
    started, previous_seconds = time.monotonic(), state["seconds"]

    def save():
        state.update(parameters=representation_parameters(model),
                     optimizer=copy.deepcopy(optimizer.state_dict()), rng=_rng_state(),
                     seconds=previous_seconds + time.monotonic() - started)
        if "summary" in state:
            state["summary"]["seconds"] = state["seconds"]
        store.checkpoint(state, progress={"stage": "distillation complete" if state["done"] else
            "warm-started projector/LSTM KL distillation", "epoch": state["epoch"],
            "cursor": state["cursor"], "total": max_epochs, "steps": state["steps"],
            "exposures": state["exposures"], "original_exposures": state["original_exposures"],
            "new_exposures": state["new_exposures"], "seconds": state["seconds"], "curves": state["curves"]})
        check()

    def curve():
        row = {"epoch": state["epoch"], "exposures": state["exposures"],
               "original_exposures": state["original_exposures"], "new_exposures": state["new_exposures"]}
        for split_name, split in (("train", train), ("validation", valid)):
            for origin in (None, "original", "new"):
                prefix = split_name + "_" + (origin + "_" if origin else "")
                subset = [r for r in split if origin is None or r["origin"] == origin]
                row.update({prefix + k: v for k, v in _assessment(model, subset).items()})
        if state["curves"]:
            row["validation_kl_change_from_epoch0"] = row["validation_kl"] - state["curves"][0]["validation_kl"]
        else:
            row["validation_kl_change_from_epoch0"] = 0.
        state["curves"].append(row)
        snapshot = {"epoch": state["epoch"], "parameters": representation_parameters(model),
                    "optimizer": copy.deepcopy(optimizer.state_dict()), "rng": _rng_state(),
                    "order_rng": state["order_rng"].clone(), "curve": copy.deepcopy(row),
                    **{k: copy.deepcopy(state[k]) for k in ("cursor", "order", "steps", "exposures",
                                                          "original_exposures", "new_exposures")}}
        state["epoch_checkpoints"].append(snapshot)
        if state["best"] is None or row["validation_kl"] < state["best"]["kl"]:
            state["best"] = {"epoch": state["epoch"], "kl": row["validation_kl"],
                             "parameters": snapshot["parameters"]}

    if not state["done"]:
        if not state["curves"]:
            curve()
            save()

        def exhausted():
            return state["epoch"] >= max_epochs or (
                state["epoch"] >= min_epochs and state["epoch"] - state["best"]["epoch"] >= patience)

        while not exhausted():
            if state["order"] is None:
                generator = torch.Generator()
                generator.set_state(state["order_rng"])
                state["order"] = torch.randperm(len(train), generator=generator).tolist()
                state["order_rng"] = generator.get_state()
            while state["cursor"] < len(train):
                indices = state["order"][state["cursor"]:state["cursor"] + batch_size]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for i in indices:
                    logp = _log_probabilities(_output(model, train[i])[0])
                    q = train[i]["teacher_probabilities"].detach().reshape(1, 8).to(logp)
                    losses.append(F.kl_div(logp, q, reduction="batchmean"))
                value = torch.stack(losses).mean()
                if not torch.isfinite(value):
                    raise FloatingPointError("nonfinite distillation loss")
                value.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                    raise FloatingPointError("missing or nonfinite distillation gradient")
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in parameters):
                    raise FloatingPointError("nonfinite distillation parameter")
                state["cursor"] += len(indices)
                state["steps"] += 1
                state["exposures"] += len(indices)
                for i in indices:
                    state[train[i]["origin"] + "_exposures"] += 1
                save()
            state["epoch"] += 1
            state.update(cursor=0, order=None)
            curve()
            save()
        state["done"] = True
        state["selected_parameters"] = copy.deepcopy(state["best"]["parameters"])
        state["summary"] = {"curves": state["curves"], "selected_epoch": state["best"]["epoch"],
            "exposures": state["exposures"], "original_exposures": state["original_exposures"],
            "new_exposures": state["new_exposures"], "steps": state["steps"],
            "train_count": len(train), "validation_count": len(valid),
            "original_count": sum(r["origin"] == "original" for r in records),
            "new_count": sum(r["origin"] == "new" for r in records),
            **{f"{origin}_{split_name}_count": sum(r["origin"] == origin for r in split)
               for origin in ("original", "new") for split_name, split in
               (("train", train), ("validation", valid))},
            "training_ids": [r["id"] for r in train], "validation_ids": [r["id"] for r in valid],
            "seeds": seeds, "protocol": identity["protocol"], "trainable_parameters": trainable,
            "initial_pi_used": False, "stm_neutral": True}
        save()
    restore_representation(model, state["selected_parameters"])
    model.requires_grad_(False)
    if any(not torch.equal(representation_parameters(model)[n], v) for n, v in neutral.items()):
        raise ValueError("STM changed during LTM-only distillation")
    _assert_neutral(model)
    if hasattr(model, "mark_published"):
        model.mark_published()
    return copy.deepcopy(state["summary"])
