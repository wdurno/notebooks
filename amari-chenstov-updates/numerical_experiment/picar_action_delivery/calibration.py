"""Training-only FD influence calibration after FD-free shape selection.

Disposable learners reuse cached observations and the inherited fit arithmetic.
No validation, task-return selection, acquisition or retirement occurs here.
"""

from dataclasses import asdict, replace
import math
import statistics

import torch

from src.seeding import derive_component_seed
from numerical_experiment.picar_stm_shape.numerics import (
    FD_STRENGTH, STRENGTH_MULTIPLIERS, _digest, _movement, _schedule,
    _source_heads, _summarize, create_learner, select_strength,
)
from .config import seed as named_seed


CALIBRATION_SEED = named_seed("calibration")
FD_SHAPES = ("A1", "A2", "H1", "H2")


def _informative(row):
    ratio = row["median_fd_data_stm_ratio"]
    return ratio is not None and math.isfinite(ratio) and ratio > 1e-12


def calibrate(source, base_recipe, selected_shape, store, check=lambda: None, *,
              fits=6, warmup_fits=3, seed=CALIBRATION_SEED):
    """Measure H1/lambda0 and lambda0*{.25,1,4} for the selected shape.

    ``recipes`` and ``selection`` contain only ``selected_shape``. H1/lambda0
    is always measured afresh, sharing its run with the grid when H1 is
    selected. All candidates start from the same source and named seed, use
    the same cached schedule, and discard the first three fits by default.
    A provisional inherited-strength fallback never passes this gate.

    ``store`` uses RunStore's load_checkpoint/checkpoint API, or may be None
    for disposable tests. Only numerical failures become unhealthy results;
    interruption propagates so the last accepted fit can be resumed exactly.
    """
    if selected_shape not in FD_SHAPES:
        raise ValueError("selected_shape must be A1, A2, H1 or H2")
    if (type(fits) is not int or type(warmup_fits) is not int
            or warmup_fits < 2 or fits <= warmup_fits):
        raise ValueError("calibration needs several accepted warmups and later measured fits")
    movement_seeds = [derive_component_seed(seed, f"fix12:calibration:predictive_kl:{i}")
                      for i in range(fits)]
    schedule = _schedule(source["train"], base_recipe, fits)
    grid = [(selected_shape, FD_STRENGTH*m) for m in STRENGTH_MULTIPLIERS]
    reference_key = ("H1", FD_STRENGTH)
    runs = [reference_key] + [key for key in grid if key != reference_key]
    identity = {"schema": 1, "recipe": asdict(base_recipe),
                "source": _digest(source["learner"]),
                "heads": _digest(_source_heads(source).state_dict()),
                "parameters": _digest(source.get("parameters", {})),
                "selected_shape": selected_shape, "schedule": _digest(schedule),
                "fits": fits, "warmup_fits": warmup_fits, "seed": seed,
                "seed_name": "plan19-fix12:calibration", "movement_seeds": movement_seeds}
    state = store.load_checkpoint(trusted=True) if store is not None else None
    if state is None:
        state = {"identity": identity, "candidate": 0, "rows": [],
                 "results": [], "learner": None}
    elif state.get("identity") != identity:
        raise ValueError("cached calibration resume identity differs")

    def save():
        if store is not None:
            store.checkpoint(state, progress={"stage": "selected-shape training-only FD calibration",
                "selected_shape": selected_shape, "candidate": state["candidate"],
                "total": len(runs), "accepted_fits": len(state["rows"]),
                "fits_per_candidate": fits})
        check()

    while state["candidate"] < len(runs):
        shape, strength = runs[state["candidate"]]
        learner = create_learner(source, shape, replace(base_recipe, fd_strength=strength), seed)
        if state["learner"] is not None:
            learner.load_state_dict(state["learner"])
        error = None
        try:
            for index in range(len(state["rows"]), fits):
                records, clock = schedule[index]
                before = learner.vector.clone()
                # Movement diagnostics use this fit's design without spending its RNG.
                target_rng = learner.generators["targets"].get_state()
                try:
                    data, design, _ = learner.design(records)
                finally:
                    learner.generators["targets"].set_state(target_rng)
                metric = learner.fit(records, clock, check)
                metric.update(_movement(learner, before, data, design, movement_seeds[index]))
                metric.update(fit_index=index, measured=index >= warmup_fits)
                state["rows"].append(metric)
                state["learner"] = learner.state_dict()
                save()
        except (FloatingPointError, torch.linalg.LinAlgError) as exception:
            error = f"{type(exception).__name__}: {exception}"
        row = _summarize(shape, strength, state["rows"], warmup_fits, error)
        row["ratio_informative"] = _informative(row)
        state["results"].append(row)
        state.update(candidate=state["candidate"]+1, rows=[], learner=None)
        save()

    by_key = {(row["shape"], row["fd_strength"]): row for row in state["results"]}
    reference = by_key[reference_key]
    reference_ratio = reference["median_fd_data_stm_ratio"] if reference["healthy"] else None
    candidates = [by_key[key] for key in grid]
    selected = select_strength(candidates, reference_ratio)
    chosen = by_key[(selected_shape, selected["fd_strength"])]
    passed = (not selected["provisional"] and reference["healthy"]
              and reference["ratio_informative"] and chosen["healthy"]
              and chosen["ratio_informative"])
    timings = []
    for row in state["results"]:
        samples = sorted(fit["update_seconds"] for fit in row["fits"])
        timings.append({"shape": row["shape"], "fd_strength": row["fd_strength"],
                        "fit_seconds": statistics.median(samples) if samples else None,
                        "fit_p90_seconds": samples[math.ceil(.9*len(samples))-1] if samples else None,
                        "fit_samples_seconds": samples,
                        "scope": "complete transfer-inclusive cached CPU fits"})
    return {"schema": 1, "selected_shape": selected_shape, "passed": passed,
            "recipes": {selected_shape: asdict(replace(base_recipe, fd_strength=selected["fd_strength"]))},
            "candidates": candidates, "selection": {selected_shape: selected},
            "reference": reference, "reference_ratio": reference_ratio, "timings": timings,
            "identity": identity, "new_observations": 0, "retired_observations": 0,
            "validation_used": False, "task_return_used": False,
            "learning_rate": base_recipe.learning_rate, "learning_rate_changed": False,
            "warmup_fits": warmup_fits, "fits_per_candidate": fits,
            "age_design": "ordered bounded source cohort; local ordinal arrivals, increasing fit clock",
            "selection_rule": "log-distance of median weighted FD/data STM-gradient ratio after warmups"}
