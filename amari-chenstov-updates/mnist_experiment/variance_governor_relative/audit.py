"""Paired complete-fit audit on model-generated targets at saved states."""

import time
import numpy as np
import torch

from mnist_experiment.fisher_memory_stm_capacity import model as capacity
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration.runner import settings as fit_settings
from mnist_experiment.fisher_memory_regression.config import Recipe
from mnist_experiment.variance_governor.numerics import metric_values
from mnist_experiment.variance_governor_stm.learner import prepare_objective, reduced_solve
from .config import CAPS, component_seed
from .numerics import forecast_exact, select_relative


def paired_variance_interval(values, reference, rng, repeats=500):
    # Inputs are already weighted prediction vectors; resample whole target draws.
    q = len(values)
    indices = rng.integers(0, q, (repeats, q))
    def traces(x):
        return np.var(x[indices], axis=1, ddof=1).sum(axis=-1)
    return np.quantile(traces(values) - traces(reference), [.025, .975]).tolist()


def run_snapshot(snapshot, cfg, rho, draws, check):
    started = time.perf_counter()
    theta = snapshot["theta"].to(cfg.device).clone()
    x, rx, ry, ages = (snapshot[n].to(theta) for n in ("new_x", "replay_x", "replay_y", "ages"))
    settings = fit_settings(cfg, Recipe.from_mapping(snapshot["recipe"]))
    seed = snapshot["seed"]
    with capacity.use_chart("head_r1"), bindings():
        model, layout = capacity.build_model(0, device=theta.device, dtype=theta.dtype)
        layout.assert_metadata(snapshot["layout"])
        ltm, stm = capacity.memory_indices(layout)
        args = (rx, ry, ages, snapshot["fisher"], snapshot["anchor"], "fd_replay_ewc", settings, seed, check)
        forecast = forecast_exact(model, layout, theta, x, rx, snapshot["fisher"],
            settings, 1., caps=CAPS, check=check)
        selected = select_relative(forecast["caps"], forecast["variances"], rho)["dimension"]
        dims = sorted({0, 8, selected, len(stm)})
        rng = torch.Generator(device="cpu").manual_seed(component_seed(seed, "audit_targets"))
        base = capacity.flat_prediction(model, layout, theta, x).detach()
        targets = [(base.double() + 2 * torch.randn(base.shape, generator=rng, dtype=torch.float64)
                    .to(base.device)).to(base) for _ in range(draws)]
        fits, proxies, real = {}, {}, {}
        for k in dims:
            j = forecast["caps"].index(k)
            trace = forecast["variances"][j]
            motions, preds = [], []
            for target in targets:
                check()
                obj, _ = prepare_objective(model, layout, theta, x, target, *args, c_s=1.)
                accepted, diagnostics = reduced_solve(theta, obj, settings, ltm, stm, forecast["basis"], k, check)
                if diagnostics["solver_failed"]:
                    raise ValueError("invalid complete-fit audit solve")
                motions.append((accepted - theta).double())
                with torch.no_grad():
                    def scaled(inputs, w):
                        return capacity.flat_prediction(model, layout, accepted, inputs).double().flatten() * (
                            w / (4 * len(inputs)))**.5
                    pieces = [scaled(x, .5 if len(rx) else 1.)]
                    if len(rx):
                        pieces.append(scaled(rx, .5))
                    preds.append(torch.cat(pieces))
            motion = torch.stack(motions)
            linear = metric_values(motion - motion.mean(0), forecast["jac_new"], forecast["jac_replay"])
            real[k] = torch.stack(preds).cpu().numpy()
            proxies[k] = trace
            fits[k] = dict(k=k, forecast_variance=trace, actual_variance=float(real[k].var(axis=0, ddof=1).sum()),
                linearized_fit_variance=float(linear.sum() / (draws - 1)))
        for k, result in fits.items():
            result.update(forecast_delta=proxies[k] - proxies[0],
                actual_delta=result["actual_variance"] - fits[0]["actual_variance"],
                paired_delta_interval=paired_variance_interval(real[k], real[0],
                    np.random.default_rng(component_seed(seed, "audit_paired_variance"))) if k else [0., 0.])
    return dict(n=snapshot["n"], rho=rho, selected_k=selected, draws=draws,
        fits=list(fits.values()), seconds=time.perf_counter() - started,
        qualification="Conditional synthetic-target audit; small changes can be unresolved.")
