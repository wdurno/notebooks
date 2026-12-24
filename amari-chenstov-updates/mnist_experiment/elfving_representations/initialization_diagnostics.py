"""Read-only encoder gradient and numerical checks on the common pilot A path."""

import math
from statistics import median
import time

import torch

from mnist_experiment.fisher_memory_regression.runtime import synchronize

from .numerics import diagnostics, penalty


ARMS = tuple("BCDEFG")
PILOT_EPSILONS = (1e-8, 1e-6, 1e-4)
SOLVE_TOLERANCE = 1e-8


def finite_json(value):
    if isinstance(value, torch.Tensor):
        return finite_json(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def gradient_check(task, auxiliary, encoder):
    task, auxiliary = task[encoder].double(), auxiliary[encoder].double()
    task_norm, auxiliary_norm = float(task.norm()), float(auxiliary.norm())
    valid = math.isfinite(task_norm) and task_norm > 0 and math.isfinite(auxiliary_norm)
    return dict(task_encoder_norm=task_norm, auxiliary_encoder_norm=auxiliary_norm,
                ratio=auxiliary_norm / task_norm if valid else None,
                cosine=float(task @ auxiliary) / (task_norm * auxiliary_norm)
                    if valid and auxiliary_norm > 0 else None)


def pilot_batch(theta, encoder, task_loss, support, horizontal, vertical, targets, gaps,
                oracle, *, epsilons, variance_floor, check):
    """Compare all epsilons on the same current features and A task gradients."""
    task_grad, = torch.autograd.grad(task_loss, theta, retain_graph=True)
    values = {}
    comparable = {}
    for epsilon in epsilons:
        check()
        reports = {}
        for arm in ARMS:
            pair = horizontal if arm in "DE" else vertical if arm in "FG" else (None, None)
            synchronize(theta.device)
            started = time.perf_counter()
            try:
                loss = penalty(arm, support, *pair, gaps if arm in "FG" else None,
                               epsilon=epsilon, variance_floor=variance_floor, target=oracle)
                gradient, = torch.autograd.grad(loss, theta, retain_graph=True)
                synchronize(theta.device)
                row = gradient_check(task_grad, gradient, encoder)
                row.update(loss=float(loss.detach()), penalty_and_backward_seconds=time.perf_counter() - started)
                if row["ratio"] is not None and math.isfinite(row["loss"]):
                    if arm not in comparable:
                        comparable[arm] = row["loss"], gradient[encoder].detach().double()
                    ref_loss, ref_grad = comparable[arm]
                    row.update(relative_loss_change=abs(row["loss"] - ref_loss) / max(abs(ref_loss), 1e-30),
                               relative_gradient_change=float((gradient[encoder] - ref_grad).norm()
                                                              / ref_grad.norm().clamp_min(1e-30)))
                reports[arm] = row
            except (ValueError, torch.linalg.LinAlgError) as exc:
                reports[arm] = dict(error=str(exc), ratio=None)
        try:
            h = diagnostics(support, *horizontal, epsilon=epsilon, variance_floor=variance_floor)
            v = diagnostics(support, *vertical, gaps, target=targets, epsilon=epsilon,
                            variance_floor=variance_floor)
            worst = max(float(d["solve_relative_residual"].max()) for d in (h, v)) if all(
                "solve_relative_residual" in d for d in (h, v)) else None
        except (ValueError, torch.linalg.LinAlgError) as exc:
            h = v = dict(error=str(exc))
            worst = None
        values[f"{epsilon:g}"] = finite_json(dict(arms=reports, horizontal=h, vertical=v,
                                                 max_solve_residual=worst))
    return values


def summarize_pilot(samples, epsilons):
    by_epsilon = {}
    recommended = None
    for epsilon in sorted(epsilons):
        key = f"{epsilon:g}"
        snapshots = [sample["by_epsilon"][key] for sample in samples]
        ratios = {}
        for arm in ARMS:
            observed = [snapshot["arms"][arm]["ratio"] for snapshot in snapshots]
            ratios[arm] = median(observed) if observed and all(x is not None for x in observed) else None
        residuals = [snapshot["max_solve_residual"] for snapshot in snapshots]
        worst = max(residuals) if residuals and all(x is not None for x in residuals) else None
        passed = (worst is not None and worst < SOLVE_TOLERANCE
                  and all(x is not None for x in ratios.values())
                  and all(row.get("loss") is not None for snapshot in snapshots
                          for row in snapshot["arms"].values()))
        if passed and recommended is None:
            recommended = epsilon
        by_epsilon[key] = dict(epsilon=epsilon, gradient_ratios=ratios, max_solve_residual=worst,
                               passed=passed,
                               negligible_gradients=[arm for arm, ratio in ratios.items()
                                                      if ratio is not None and ratio <= 1e-12])
    return dict(recommended_epsilon=recommended, by_epsilon=by_epsilon, checkpoints=samples,
                solve_tolerance=SOLVE_TOLERANCE)
