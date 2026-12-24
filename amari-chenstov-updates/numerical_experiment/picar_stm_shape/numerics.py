"""Named initialization reuse and bounded, training-only numerical calibration.

No representation inference, data collection, validation selection or GPU work
is performed here. Calibration learners are disposable; source is read-only.
"""

import copy
from dataclasses import asdict, replace
import math
import statistics

import torch
from torch import nn

from src.robotics.actions import Calibration
from src.seeding import derive_component_seed
from numerical_experiment.picar_head_awac.model import Heads as OriginalHeads
from numerical_experiment.picar_head_awac.likelihood import joint_kl
from numerical_experiment.picar_initialization_repair.numerics import _digest
from .model import Heads, SHAPES, remap_initial
from .learner import Learner


FD_STRENGTH = 12.142951965332031
STRENGTH_MULTIPLIERS = (.25, 1., 4.)
CALIBRATION_SEED = 199111


def _source_heads(source):
    value = source["heads"]
    if isinstance(value, nn.Module):
        return value
    hidden = value["actor.ltm.weight"].shape[1]
    width = value["q1.0.ltm.weight"].shape[0]
    heads = OriginalHeads(hidden=hidden, width=width, seed=0)
    heads.load_state_dict(value)
    return heads


def create_learner(source, shape, recipe, seed):
    """Bootstrap from ``load_source()``'s heads/learner/train dictionary.

    ``heads`` may be a historical head module or its state dictionary. Every
    LTM vector, target, moment, anchor, archive row and counter comes from
    ``source['learner']`` unchanged. Fresh named numerical trajectory streams
    replace ALL source RNGs, including its spent initial-Fisher generator.
    ``seed`` also keys appended rank-two A rows, never the inherited A row.
    ``parameters`` (the frozen representation) is owned by the caller.
    """
    original = _source_heads(source)
    target = Heads(shape, seed, hidden=original.actor.ltm.in_features,
                   width=original.q1[0].ltm.out_features).cpu()
    state = remap_initial(source["learner"], original, target, recipe, seed)
    learner = Learner(target, recipe, seed, state["method"])
    state["rng"] = {name: torch.Generator().manual_seed(
        derive_component_seed(seed, "fix11:trajectory:" + name)).get_state()
        for name in learner.generators}
    learner.load_state_dict(state)
    return learner


def select_strength(rows, reference_ratio):
    """Select by log-distance of median STM FD/data gradient influence only.

    Missing/near-zero data denominators stay flagged in the measured rows.
    Ties prefer lambda0, then smaller lambda. An uninformative reference or
    candidate set retains lambda0 provisionally, never extrapolates the grid.
    """
    if reference_ratio is None or not math.isfinite(reference_ratio) or reference_ratio <= 1e-12:
        return {"fd_strength": FD_STRENGTH, "provisional": True,
                "reason": "H1 STM FD/data gradient reference is uninformative"}
    candidates = []
    for row in rows:
        ratio = row.get("median_fd_data_stm_ratio")
        if row.get("healthy") and ratio is not None and math.isfinite(ratio) and ratio > 1e-12:
            candidates.append((abs(math.log(ratio)-math.log(reference_ratio)), row["fd_strength"]))
    if not candidates:
        return {"fd_strength": FD_STRENGTH, "provisional": True,
                "reason": "no numerically healthy informative candidate"}
    nearest = min(distance for distance, _ in candidates)
    tied = [strength for distance, strength in candidates
            if math.isclose(distance, nearest, rel_tol=1e-12, abs_tol=1e-12)]
    strength = min(tied, key=lambda value: (value != FD_STRENGTH, value))
    return {"fd_strength": strength, "provisional": False,
            "log_distance": nearest, "reason": "nearest median STM FD/data gradient influence to H1"}


def _schedule(records, recipe, fits):
    if not records or any(r.get("validation", False) for r in records):
        raise ValueError("calibration requires nonempty source training records, never validation")
    size = min(recipe.batch_size+1, len(records))
    # A bounded ordered cached cohort; repeated optimization is not acquisition.
    pool = copy.deepcopy(records[:min(len(records), recipe.capacity+1)])
    for i, record in enumerate(pool):
        record["arrival"] = i
    result = []
    for index in range(fits):
        start = index*size % len(pool)
        chosen = [pool[(start+j) % len(pool)] for j in range(size)]
        result.append((chosen, len(pool)+index+1))
    return result


@torch.no_grad()
def _movement(learner, before, data, design, seed):
    draws = torch.randn((len(data["feature"]), learner.recipe.integration_draws, 7),
                        generator=torch.Generator().manual_seed(seed))
    kl = .5*(joint_kl(learner.coordinates, before, learner.vector, data["feature"], design, draws)
             + joint_kl(learner.coordinates, learner.vector, before, data["feature"], design, draws))
    actions = torch.zeros_like(data["action"])
    means = [learner.coordinates.predict(v, data["feature"], actions)["mean"]
             for v in (before, learner.vector)]
    controls = []
    calibration = Calibration()
    for mean in means:
        probabilities = torch.cat((mean, mean.new_zeros((len(mean), 1))), -1).softmax(-1)
        controls.append(mean.new_tensor([calibration.map_distribution(p.tolist()).steering_rad
                                         for p in probabilities]))
    displacement = learner.vector-before
    result = {"predictive_kl": float(kl.mean()),
              "steering_change_rms_rad": float((controls[1]-controls[0]).square().mean().sqrt()),
              "accepted_displacement": float(displacement.norm()),
              "accepted_ltm_displacement": float(displacement[learner.ltm].norm()),
              "accepted_stm_displacement": float(displacement[learner.stm].norm())}
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("nonfinite calibration movement diagnostic")
    return result


def _summarize(shape, strength, rows, warmup_fits, error=None):
    measured = rows[warmup_fits:]
    ratios = [r["fd_data_stm_ratio"] for row in measured for r in row["inner"]
              if r["fd_data_stm_ratio"] is not None]
    nonzero = [r for r in measured if r["accepted_displacement"] > 0]
    informative = bool(measured) and len(nonzero) == len(measured)
    result = {"shape": shape, "fd_strength": strength, "fits": rows,
              "accepted_fits": len(rows), "measured_fits": len(measured),
              "nonzero_measured_fits": len(nonzero),
              "near_zero_stm_denominators": sum(r["data_gradient_stm_near_zero"]
                  for row in measured for r in row["inner"]),
              "median_fd_data_stm_ratio": statistics.median(ratios) if ratios else None,
              "healthy": error is None and informative}
    if error is not None:
        result["error"] = error
    return result


def calibrate(source, base_recipe, store, check=lambda: None, *, fits=6, warmup_fits=3,
              seed=CALIBRATION_SEED):
    """Checkpointed bounded grid; return JSON-ready summary and ``recipes``.

    ``recipes[shape]`` is an inherited Recipe dictionary. H1 retains lambda0;
    R uses zero; A1/A2/H2 try exactly lambda0*{.25,1,4}. All start from the
    shared source, use identical cached fits and the same learning rate. The
    first three accepted fits are excluded from influence selection. No LR
    sweep or task-return-based selection is performed. ``store`` implements
    RunStore's load_checkpoint/checkpoint API, or is None for disposable tests.
    A returned provisional recipe is explicit missing evidence, not success.
    """
    if type(fits) is not int or type(warmup_fits) is not int or warmup_fits < 2 or fits <= warmup_fits:
        raise ValueError("calibration needs several accepted warmups and later measured fits")
    schedule = _schedule(source["train"], base_recipe, fits)
    candidates = [("R", 0.), ("H1", FD_STRENGTH)] + [
        (shape, FD_STRENGTH*multiplier) for shape in ("A1", "A2", "H2")
        for multiplier in STRENGTH_MULTIPLIERS]
    source_identity = {k: source["learner"][k] for k in
                       ("vector", "target", "moment", "anchor", "archive", "evaluations", "version", "retired")}
    identity = {"schema": 1, "recipe": asdict(base_recipe), "source": _digest(source_identity),
                "heads": _digest(_source_heads(source).state_dict()),
                "schedule": _digest(schedule), "fits": fits, "warmup_fits": warmup_fits, "seed": seed}
    state = store.load_checkpoint(trusted=True) if store is not None else None
    if state is None:
        state = {"identity": identity, "candidate": 0, "rows": [], "results": [], "learner": None}
    elif state.get("identity") != identity:
        raise ValueError("cached calibration resume identity differs")

    def save():
        if store is not None:
            store.checkpoint(state, progress={"stage": "cached training-only FD calibration",
                "candidate": state["candidate"], "total": len(candidates),
                "accepted_fits": len(state["rows"]), "fits_per_candidate": fits})
        check()

    while state["candidate"] < len(candidates):
        shape, strength = candidates[state["candidate"]]
        cfg = replace(base_recipe, fd_strength=strength)
        learner = create_learner(source, shape, cfg, seed)
        if state["learner"] is not None:
            learner.load_state_dict(state["learner"])
        error = None
        try:
            for index in range(len(state["rows"]), fits):
                records, acquired = schedule[index]
                before = learner.vector.clone()
                # Inspect exactly this fit's frozen design without spending RNG.
                target_rng = learner.generators["targets"].get_state()
                data, design, _ = learner.design(records)
                learner.generators["targets"].set_state(target_rng)
                metric = learner.fit(records, acquired, check)
                metric.update(_movement(learner, before, data, design,
                    derive_component_seed(seed, f"fix11:calibration:predictive_kl:{index}")))
                metric["fit_index"] = index
                metric["measured"] = index >= warmup_fits
                state["rows"].append(metric)
                state["learner"] = learner.state_dict()
                save()
        except (FloatingPointError, torch.linalg.LinAlgError) as exception:
            error = f"{type(exception).__name__}: {exception}"
        state["results"].append(_summarize(shape, strength, state["rows"], warmup_fits, error))
        state.update(candidate=state["candidate"]+1, rows=[], learner=None)
        save()
    reference = next(row for row in state["results"] if row["shape"] == "H1")
    reference_ratio = reference["median_fd_data_stm_ratio"] if reference["healthy"] else None
    selection = {"R": {"fd_strength": 0., "provisional": False, "reason": "no STM"},
                 "H1": {"fd_strength": FD_STRENGTH, "provisional": not reference["healthy"],
                        "reason": "fixed inherited reference"}}
    for shape in ("A1", "A2", "H2"):
        selection[shape] = select_strength([r for r in state["results"] if r["shape"] == shape], reference_ratio)
    timings = []
    for row in state["results"]:
        samples = sorted(fit["update_seconds"] for fit in row["fits"])
        timings.append({"shape": row["shape"], "fd_strength": row["fd_strength"],
                        "fit_seconds": statistics.median(samples) if samples else None,
                        "fit_p90_seconds": samples[math.ceil(.9*len(samples))-1] if samples else None,
                        "fit_samples_seconds": samples, "scope": "complete transfer-inclusive cached CPU fits"})
    return {"schema": 1, "recipes": {shape: asdict(replace(base_recipe,
                fd_strength=selection[shape]["fd_strength"])) for shape in SHAPES},
            "selection": selection, "candidates": state["results"], "timings": timings,
            "diagnostics": {"healthy": all(r["healthy"] for r in state["results"]),
                            "provisional_shapes": [s for s, r in selection.items() if r["provisional"]]},
            "identity": identity,
            "reference_ratio": reference_ratio, "new_observations": 0,
            "learning_rate": base_recipe.learning_rate, "learning_rate_changed": False,
            "validation_used": False, "warmup_fits": warmup_fits, "fits_per_candidate": fits,
            "age_design": "ordered bounded source cohort; local ordinal arrivals, increasing fit clock",
            "selection_rule": "log-distance of median weighted FD/data STM-gradient ratio after warmups"}
