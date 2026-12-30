"""Bounded CPU probes of sealed tune-00 A teaching data, never rollouts.

Critic rankings are model opinions, not measured causal advantages. The
affine correction fit is an expressivity probe, not a deployable checkpoint.
"""

import hashlib
import json
from pathlib import Path
import re
import time

import torch

from numerical_experiment.picar_stm_shape.model import Coordinates, Heads

from . import foundation as visual, incumbent, storage


KEY = "a-teaching-diagnostics"
PREFIX = "p3-tune-00-A-v1-teach-"
MAX_CHUNKS = 9
MAX_TICKS = 2100
RIDGE = .001
CONTROL_TOLERANCE = 5e-5


def _require(ok, message):
    if not ok:
        raise ValueError("A teaching diagnostics: " + message)


def _tensor(value, shape, name):
    value = torch.as_tensor(value, device="cpu").detach().clone()
    _require(value.shape == shape and value.is_floating_point()
             and bool(torch.isfinite(value).all()), f"invalid {name}")
    return value


def _same_record(left, right):
    if left.keys() != right.keys():
        return False
    return all(torch.equal(left[k], right[k]) if isinstance(left[k], torch.Tensor)
               else left[k] == right[k] for k in left)


def _receipt(root, folder):
    _require(re.fullmatch(re.escape(PREFIX) + r"\d{4}", folder.name) is not None,
             "only tune-00 A-v1 teaching sources are permitted")
    _require(not folder.is_symlink() and folder.resolve().parent == (root / "units").resolve(),
             "source unit must be a local teaching directory")
    _require((folder / "COMPLETED").is_file(), f"unsealed teaching chunk {folder.name}")
    receipt = storage.read(folder / "COMPLETED")
    _require({"state.pt", "summary.json"} <= receipt.keys(), "unreceipted teaching state/summary")
    for name in receipt:
        _require(Path(name).name == name and not (folder / name).is_symlink(),
                 "source receipt must contain regular local files")
    summary = storage.sealed(root, folder.name, verify=True)
    return summary, dict(unit=folder.name, completed_sha256=storage.digest(folder / "COMPLETED"),
                         files=receipt)


def load_saved(source_root, check=lambda: None):
    """Join ordered accepted traces to replay arrivals, checking every snapshot.

    Arrival is zero-based acquisition order, NOT the rollout tick (some ticks
    are not sampled). Replay is a tail of that order; overlaps must agree.
    """
    root = Path(source_root).resolve()
    _require(root.name == "phase3-a-repair-v2", "expected phase3-a-repair-v2 development source")
    folders = sorted((root / "units").glob(PREFIX + "*"))
    _require(0 < len(folders) <= MAX_CHUNKS, "missing or excessive sealed teaching chunks")
    labels, records, receipts = [], {}, []
    episode = stop = duplicates = 0
    late = None
    for folder in folders:
        check()
        _require(re.fullmatch(re.escape(PREFIX) + r"\d{4}", folder.name) is not None,
                 "unexpected teaching chunk name")
        summary, receipt = _receipt(root, folder)
        _require(summary["start"] == stop == int(folder.name[-4:])
                 and stop < summary["stop"] <= min(stop + 240, MAX_TICKS)
                 and summary["first_episode"] == episode, "noncontiguous teaching chunks/episodes")
        ticks = 0
        for row in summary["rows"]:
            _require(row["task"] in ("stop", "passage") and "layout" in row,
                     "missing scene/layout identity or non-teaching task")
            _require(row["invalid"] == 0 and len(row["trace"]) == row["ticks"],
                     "invalid action receipts or trace length")
            sequences, captures = set(), set()
            sampled = 0
            for tick_index, tick in enumerate(row["trace"]):
                _require(tick["tick"] == tick_index, "unordered episode trace")
                if not tick["sampled"]:
                    continue
                coached = tick["takeover"]
                _require(type(coached) is bool and tick.get("accepted") is True
                         and tick.get("latent_matched") is True
                         and tick.get("latent_source") == ("supervisor" if coached else "policy_sample")
                         and (not coached or tick["watched"])
                         and tick["capture"] == tick.get("delivered_capture")
                         and tick.get("sequence") is not None
                         and tick["sequence"] not in sequences and tick["capture"] not in captures,
                         "unverified accepted residual provenance")
                sequences.add(tick["sequence"])
                captures.add(tick["capture"])
                residual = _tensor(tick["issued_residual"], (7,), "issued residual").float()
                executed = _tensor(tick["executed"], (2,), "executed control").float()
                labels.append(dict(arrival=len(labels), coached=coached, task=row["task"],
                                   layout=row["layout"], scene=[row["task"], row["layout"]],
                                   episode=episode, unit=folder.name, tick=tick_index,
                                   capture=tick["capture"], residual=residual, executed=executed))
                sampled += 1
            _require(sampled == row["trained"], "sampled trace/acquisition count differs in episode")
            ticks += row["ticks"]
            episode += 1
        _require(ticks == summary["stop"] - stop, "chunk tick accounting differs")
        late = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
        acquired = len(labels)
        corrections = sum(label["coached"] for label in labels)
        _require(late["acquired"] == summary["agent"]["acquired"] == acquired
                 and late["supervisor_labels"] == summary["agent"]["supervisor_residual_labels"] == corrections
                 and late["policy_labels"] == summary["agent"]["policy_residual_labels"] == acquired - corrections,
                 "snapshot/trace acquisition or correction counts differ")
        _require(late.get("backup") == "actor_mean" and late.get("a_repair_schema") == 1,
                 "expected repaired actor-mean teaching checkpoint")
        replay = late["replay"]
        capacity = late["learner"]["recipe"]["capacity"]
        _require(len(replay) == min(capacity, acquired) == summary["agent"]["replay"]
                 and late["learner"]["retired"] == summary["agent"]["retired"] == acquired - len(replay),
                 "snapshot replay/retirement accounting differs")
        _require([r["arrival"] for r in replay] == list(range(acquired - len(replay), acquired)),
                 "replay arrivals are not the acquired tail")
        for record in replay:
            arrival = record["arrival"]
            _require(type(arrival) is int, "noninteger replay arrival")
            feature = _tensor(record["feature"], (96,), "frozen feature")
            action = _tensor(record["action"], (7,), "replay action")
            _require(torch.equal(action, labels[arrival]["residual"]),
                     f"issued_residual differs exactly at replay arrival {arrival}")
            if arrival in records:
                _require(_same_record(records[arrival], record), f"conflicting duplicate arrival {arrival}")
                duplicates += 1
            else:
                records[arrival] = {**record, "feature": feature, "action": action}
        receipts.append(receipt)
        stop = summary["stop"]
    _require(set(records) == set(range(len(labels))),
             "saved replay snapshots do not cover every accepted arrival; cannot fabricate features/labels")
    rows = [{**records[i], **labels[i]} for i in range(len(labels))]
    return rows, late["learner"], dict(receipts=receipts, accepted=len(labels), episodes=episode,
                                      ticks=stop, duplicate_replay_records=duplicates,
                                      unique_records=len(rows), corrections=sum(r["coached"] for r in rows))


def group_split(rows, seed):
    """Hold out whole layouts, including all repeated episodes of each layout."""
    groups = sorted({str(row["layout"]) for row in rows})
    if len(groups) < 2:
        return list(range(len(rows))), [], groups, []
    order = torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed)).tolist()
    held = {groups[i] for i in order[:max(1, (len(groups) + 3) // 4)]}
    train = [i for i, row in enumerate(rows) if str(row["layout"]) not in held]
    valid = [i for i, row in enumerate(rows) if str(row["layout"]) in held]
    return train, valid, sorted(set(groups) - held), sorted(held)


class SavedHead:
    """Only CPU heads and reference vectors; no learner, optimizer, Fisher or RNG restore."""

    def __init__(self, state):
        self.heads = Heads("H1", 0, hidden=96).cpu().eval()
        self.coordinates = Coordinates(self.heads)
        _require(state.get("shape", "H1") == "H1" and state.get("schema") in (1, 2)
                 and state.get("inventory") == self.coordinates.inventory(), "unsupported head inventory/schema")
        size = self.coordinates.vector().shape
        self.vector = _tensor(state["vector"], size, "head vector").float()
        self.target = _tensor(state["target"], size, "target vector").float()
        buffers = dict(self.heads.named_buffers())
        _require(state.get("buffers", {}).keys() == buffers.keys(), "missing head buffers")
        with torch.no_grad():
            for name, buffer in buffers.items():
                buffer.copy_(_tensor(state["buffers"][name], buffer.shape, "head buffer"))
        self.recipe = dict(state["recipe"])
        _require(self.recipe["temperature"] > 0 and self.recipe["action_variance"] > 0
                 and self.recipe["integration_draws"] == 4, "unsupported AWAC design")

    def predict(self, vector, features, actions):
        return self.coordinates.predict(vector, features, actions)


def _stats(value):
    if not value.numel():
        return None
    _require(bool(torch.isfinite(value).all()), "nonfinite probe output")
    return dict(mean=float(value.mean()), min=float(value.min()), max=float(value.max()))


@torch.no_grad()
def ranking(head, rows, draws):
    features = torch.stack([r["feature"] for r in rows]).float()
    actions = torch.stack([r["action"] for r in rows]).float()
    mask = torch.tensor([r["coached"] for r in rows], dtype=torch.bool)
    # Match reference_design exactly: both critics and policy use target.
    current = head.predict(head.target, features, actions)
    mean = head.predict(head.target, features, torch.zeros_like(actions))["mean"]
    at_mean = head.predict(head.target, features, mean)
    candidates = mean[:, None, :] + head.recipe["action_variance"] ** .5 * draws
    sampled = head.predict(head.target, features[:, None, :].expand(-1, draws.shape[1], -1), candidates)
    q = torch.minimum(current["q1"], current["q2"])
    delta = q - torch.minimum(at_mean["q1"], at_mean["q2"])
    advantage = q - torch.minimum(sampled["q1"], sampled["q2"]).mean(-1)
    logs = advantage / head.recipe["temperature"]
    weights = logs.clamp(-head.recipe["log_weight_bound"], head.recipe["log_weight_bound"]).exp()
    result = dict(q_minus_target_mean=_stats(delta), awac_weight=_stats(weights),
                  correction_fraction=float(mask.float().mean()),
                  correction_precision_share=float(weights[mask].sum() / weights.sum()),
                  correction_precision_share_beta4=float((weights[mask].sum() + 4 * mask.sum())
                                                        / (weights.sum() + 4 * mask.sum())),
                  clipped_weight_fraction=float((logs.abs() > head.recipe["log_weight_bound"]).float().mean()))
    for name, selected in (("corrections", mask), ("autonomous", ~mask)):
        result[name] = dict(n=int(selected.sum()), q_minus_target_mean=_stats(delta[selected]),
                            awac_weight=_stats(weights[selected]),
                            positive_q_fraction=float((delta[selected] > 0).float().mean())
                            if selected.any() else None)
    return result, delta, weights


def reconstruct_base(row):
    """Invert ONLY the known canonical supervisor chart, never policy samples.

    Saved executed controls and float32 residuals make this approximate; both
    the canonical latent and executed-control round trips must verify.
    """
    _require(row["coached"], "base inversion is only valid for supervisor labels")
    executed = visual.decode(row["executed"].tolist())
    absolute = incumbent.logits(executed, "cpu") - row["action"]
    probs = torch.cat((absolute, absolute.new_zeros(1))).softmax(0)
    weights = ((probs - incumbent.EPS) / (1 - 8 * incumbent.EPS)).clamp_min(0)
    weights /= weights.sum()
    base = visual.decode([float(weights[1] - weights[0]), float(weights[:3].sum() - weights[3])])
    mapped = torch.from_numpy(visual.encode(incumbent.control_from_residual(base, row["action"])))
    error = float((mapped - row["executed"]).abs().max())
    residual = incumbent.logits(executed, "cpu") - incumbent.logits(base, "cpu")
    if error > CONTROL_TOLERANCE or not torch.allclose(residual, row["action"], atol=.001, rtol=0):
        return None, error
    return base, error


@torch.no_grad()
def correction_fit(initial, rows, seed, check=lambda: None):
    corrections = [r for r in rows if r["coached"]]
    warnings = []
    train, held, train_groups, held_groups = group_split(corrections, seed)
    result = dict(n=len(corrections), family="affine 96 -> 7, existing H1 actor family",
                  ridge=RIDGE, split_by="layout", train_layouts=train_groups, heldout_layouts=held_groups,
                  train_arrivals=[corrections[i]["arrival"] for i in train],
                  heldout_arrivals=[corrections[i]["arrival"] for i in held],
                  interpretation="Frozen-feature expressivity/generalization probe, not policy performance.")
    if len(train) < 2 or not held:
        message = "Insufficient correction samples/layouts for a leakage-free heldout fit; probe omitted."
        warnings.append(message)
        result.update(status="inconclusive", message=message, latent_error=None,
                      motor_error_before=None, motor_error_after=None, heldout_motor_error=None)
        return result, None, warnings
    if len(train) < 97 or len(held) < 20:
        warnings.append("Few correction labels relative to 97 affine coefficients per output; heldout error is uncertain.")
    if len({r["task"] for r in corrections}) < 2 or len(train_groups) < 2 or len(held_groups) < 2:
        warnings.append("Limited scene/layout diversity; this split does not establish broad generalization.")
    x = torch.stack([r["feature"] for r in corrections]).double()
    x = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), 1)
    y = torch.stack([r["action"] for r in corrections]).double()
    baseline = initial.predict(initial.vector, x[:, :96].float(), torch.zeros_like(y).float())["mean"].double()
    check()
    xt, residual = x[train], (y - baseline)[train]
    # A fixed ridge fit of a delta affine map, with no validation-based tuning.
    delta = torch.linalg.solve(xt.T @ xt / len(train) + RIDGE * torch.eye(97, dtype=x.dtype),
                               xt.T @ residual / len(train))
    after = baseline + x @ delta
    rank = int(torch.linalg.matrix_rank(xt))
    result["train_design_rank"] = rank
    if rank < 97:
        warnings.append("Training features are rank deficient; ridge selects one affine fit, not an identifiable head.")
    bases, errors = zip(*(reconstruct_base(r) for r in corrections), strict=True)
    physical = all(base is not None for base in bases)
    result["base_reconstruction"] = dict(available=physical, normalized_control_tolerance=CONTROL_TOLERANCE,
                                          max_roundtrip_error=max(errors), method="canonical supervisor chart inversion")
    if not physical:
        warnings.append("Base-control reconstruction did not verify for all corrections; motor-error metrics omitted.")

    def metrics(prediction, indices):
        value = dict(n=len(indices), latent_mse=float((prediction[indices] - y[indices]).square().mean()))
        if physical:
            predictions, targets, normalized_predictions, normalized_targets = [], [], [], []
            for i in indices:
                control = incumbent.control_from_residual(bases[i], prediction[i].float())
                target = visual.decode(corrections[i]["executed"].tolist())
                predictions.append([control.steering_rad, control.drive_mps])
                targets.append([target.steering_rad, target.drive_mps])
                normalized_predictions.append(visual.encode(control).tolist())
                normalized_targets.append(visual.encode(target).tolist())
            mse = (torch.tensor(predictions) - torch.tensor(targets)).square().mean(0)
            motor_error = (torch.tensor(normalized_predictions) - torch.tensor(normalized_targets)).square().mean()
            value.update(steering_mse_rad2=float(mse[0]), drive_mse_mps2=float(mse[1]),
                         motor_error=float(motor_error))
        return value

    for name, indices in (("train", train), ("heldout", held)):
        before_metrics, after_metrics = metrics(baseline, indices), metrics(after, indices)
        result[name] = dict(before=before_metrics, after=after_metrics,
                            latent_mse_change=after_metrics["latent_mse"] - before_metrics["latent_mse"])
    if result["heldout"]["latent_mse_change"] >= 0:
        warnings.append("Affine correction fit did not improve heldout latent error; hypothesis remains unsupported.")
    result.update(status="inconclusive" if warnings else "measured",
                  message=(f"Affine correction fit on {len(train)} labels, held out {len(held)} by layout; "
                           f"heldout latent MSE {result['heldout']['before']['latent_mse']:.4g} -> "
                           f"{result['heldout']['after']['latent_mse']:.4g}. "
                           + ("Motor error uses reconstructed bases and normalized controls."
                              if physical else "Motor error unavailable: base reconstruction did not verify.")),
                  latent_error=result["heldout"]["after"]["latent_mse"],
                  motor_error_before=result["train"]["before"].get("motor_error"),
                  motor_error_after=result["train"]["after"].get("motor_error"),
                  heldout_motor_error_before=result["heldout"]["before"].get("motor_error"),
                  heldout_motor_error=result["heldout"]["after"].get("motor_error"),
                  motor_error_units="mean squared visual.encode steering/speed; dimensionless")
    return result, dict(schema=1, diagnostic_only=True, delta_affine=delta,
                        basis="96 frozen features followed by constant 1"), warnings


def _fingerprint(state):
    digest = hashlib.sha256(json.dumps(state["recipe"], sort_keys=True).encode())
    for name, value in sorted({"vector": state["vector"], "target": state["target"],
                               **state.get("buffers", {})}.items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def run(c, initial_state, source_root):
    """Publish one immutable saved-data diagnostic unit; all computation is CPU."""
    root, source = Path(c.root).resolve(), Path(source_root).resolve()
    _require(root != source and source not in root.parents and root not in source.parents,
             "diagnostics require a separate output root")
    if (root / "units" / KEY).exists():
        kept = storage.sealed(root, KEY, verify=True)
        _require(kept.get("schema") == 1 and kept["source"] == str(source)
                 and kept["initial_head_sha256"] == _fingerprint(initial_state), "saved diagnostic identity differs")
        for receipt in kept["provenance"]["receipts"]:
            _, current = _receipt(source, source / "units" / receipt["unit"])
            _require(current == receipt, "source fingerprint changed since diagnostics")
        return kept
    c.operation_is("3A", "CPU saved-teaching ranking and correction-fit diagnostics", 2, rate_unit="probes")
    c.guard()
    started, start_time = time.monotonic(), storage.now()
    rows, late_state, provenance = load_saved(source, c.guard)
    _require(bool(rows), "no verified saved observations")
    initial, late = SavedHead(initial_state), SavedHead(late_state)
    _require(initial.recipe == late.recipe, "initial/later reference recipes differ")
    seeds = {name: c.seed("a-teaching-diagnostics:" + name) for name in ("awac-draws", "layout-split")}
    draws = torch.randn((len(rows), 4, 7), generator=torch.Generator().manual_seed(seeds["awac-draws"]))
    before, delta0, weights0 = ranking(initial, rows, draws)
    c.guard()
    after, delta1, weights1 = ranking(late, rows, draws)
    correction_mask = torch.tensor([r["coached"] for r in rows], dtype=torch.bool)
    comparison = dict(initialized=before, later=after, matched_arrivals=[r["arrival"] for r in rows],
                      later_checkpoint=provenance["receipts"][-1]["unit"],
                      reference="target vector twin-min Q and target actor on the same frozen saved states",
                      awac_baseline="mean twin-min Q over four paired Gaussian policy draws, as existing learner",
                      interpretation="Critic opinion only; not true causal advantage or evidence of correction utility.",
                      correction_q_difference_change=_stats((delta1 - delta0)[correction_mask]),
                      correction_weight_change=_stats((weights1 - weights0)[correction_mask]),
                      correction_precision_share_change=after["correction_precision_share"] - before["correction_precision_share"])
    comparison.update(status="measured" if provenance["corrections"] else "inconclusive",
                      correction_preferred_fraction=after["corrections"]["positive_q_fraction"],
                      mean_advantage=after["corrections"]["q_minus_target_mean"]["mean"]
                      if provenance["corrections"] else None,
                      mean_advantage_definition="correction-minus-target-mean twin-min Q, not causal advantage",
                      message=(f"State-matched target-critic opinions on {len(rows)} unique saved labels "
                               f"({provenance['corrections']} corrections). AWAC correction precision share "
                               f"{before['correction_precision_share']:.1%} -> {after['correction_precision_share']:.1%}; "
                               "rankings are not true causal advantages."))
    fit, fit_state, warnings = correction_fit(initial, rows, seeds["layout-split"], c.guard)
    if provenance["ticks"] < MAX_TICKS:
        warnings.append("Only a contiguous sealed prefix of the 2100-tick development history was available.")
    if provenance["corrections"] == 0 or provenance["corrections"] == len(rows):
        warnings.append("Correction/autonomous diversity is insufficient for a weighting comparison.")
    if after["corrections"]["positive_q_fraction"] is not None and after["corrections"]["positive_q_fraction"] <= .5:
        warnings.append("The later critic does not prefer most corrections to its target mean; ranking credibility is unestablished.")
    if after["awac_weight"]["max"] - after["awac_weight"]["min"] < .1:
        warnings.append("Later AWAC weights are nearly uniform; this opinion weakly discriminates delivered labels.")
    for receipt in provenance["receipts"]:
        c.guard()
        _, current = _receipt(source, source / "units" / receipt["unit"])
        _require(current == receipt, "source fingerprint changed during diagnostics")
    provenance.update(status="verified", snapshot=provenance["receipts"][-1]["unit"],
                      message=(f"Verified exact issued labels and acquisition counts across {len(provenance['receipts'])} "
                               f"sealed teaching chunks; {len(rows)} unique arrivals, {provenance['episodes']} episodes. "
                               "No screening data, new observations or teacher attention."))
    summary = dict(schema=1, artifact_schema=1, metric_schema=1, source=str(source),
                   initial_head_sha256=_fingerprint(initial_state),
                   source_fingerprint_sha256=hashlib.sha256(json.dumps(provenance["receipts"], sort_keys=True).encode()).hexdigest(),
                   code_sha256=storage.digest(Path(__file__)), device="cpu", requested_device=str(c.device),
                   torch=str(torch.__version__), dtype="float32 ranking / float64 ridge", seeds=seeds,
                   provenance=provenance, ranking=comparison, correction_fit=fit, warnings=warnings,
                   new_observations=0, new_teacher_attention_s=0, rollout_calls=0,
                   fit_exposures=len(fit.get("train_arrivals", [])) if fit_state is not None else 0,
                   started_at=start_time, completed_at=storage.now(), elapsed_s=time.monotonic() - started,
                   status="completed",
                   message=(f"Saved-data CPU diagnostics completed on {len(rows)} verified unique observations; "
                            f"{len(warnings)} interpreted warnings. No rollout, temperature search or policy deployment."),
                   hypotheses=dict(critic_ranking=dict(status="measured", message=comparison["message"]),
                                   actor_expressivity=dict(status=fit["status"], message=fit["message"]),
                                   correction_dilution=dict(status="untested", message="Precision shares describe weighting, not unique observations or causal utility."),
                                   retention=dict(status="untested", message="Saved-state probes do not measure rollout retention; use the paired development comparison.")),
                   interpretation="Inconclusive probes warn; integrity violations fail. No hypothesis gate or temperature search.")
    c.guard()
    root.mkdir(parents=True, exist_ok=True)
    with storage.unit(root, KEY) as pending:
        if fit_state is not None:
            torch.save(fit_state, pending / "diagnostic-fit.pt")
        storage.write(pending / "summary.json", summary)
    return summary
