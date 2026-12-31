"""Pre-flight checks and small independent Monte Carlo likelihood audits."""

import numpy as np
from scipy.optimize import minimize

from .fisher_geometry.gain import exact_risk, matched_alignment, mv, oracle
from .fisher_geometry.tracking import TeacherBatch, _FreshLoss, sample_teacher_batch, spiral


def schedules(instrument, radius):
    g = instrument.g
    theta = np.linspace(0, np.pi, 32, endpoint=False)
    axes = np.column_stack((np.cos(theta), np.sin(theta)))
    t = np.linspace(0., 1., 421)
    values = {"line": radius*np.sin(4*np.pi*t)[None, :, None]*axes[:, None, :],
              "spiral": spiral(t)[None, :, :], "stationary": np.zeros((1, 421, 2))}
    result = {}
    for name, path in values.items():
        F = g.fisher(path)
        result[name] = {"bounds": [path.min(axis=(0, 1)).tolist(), path.max(axis=(0, 1)).tolist()],
                        "min_fisher_eigenvalue": float(np.linalg.eigvalsh(F).min())}
        for h in (1, 8, 16, 32):
            d = path[:, h:]-path[:, :-h]
            result[name][str(h)] = np.quantile(np.sqrt(32*np.sum(d*mv(F[:, :-h], d), axis=-1)),
                                               [.05, .50, .95]).tolist()
    return result


def validation(instrument, rng, size=4096):
    g = instrument.g
    checks = []
    for a, d in (([0., 0.], [0., 0.]), ([.5, -.55], [.10, .15]),
                 ([1.1, .7], [-.2, .2]), ([-.9, .55], [.43, -.35])):
        a, d = np.array(a), np.array(d)
        theta = a+d
        lp = g.log_prob(theta)
        score = instrument.score(a[None])
        F, inverse = score[3:5]
        mu, V = instrument.moments(score, lp[None], 32)
        pi, K, T, rhs, _, good = oracle(-d[None], F, mu, V)
        np.testing.assert_allclose(K@T, rhs, atol=1e-12)
        np.testing.assert_allclose(F[0], g.score_fisher(a), atol=1e-12)
        if not good.all():
            raise ValueError("invalid oracle at validation point")
        if not d.any():
            np.testing.assert_allclose(mu, 0., atol=1e-12)
            np.testing.assert_allclose(V, inverse/32., atol=1e-12)
        np.testing.assert_array_less(exact_risk(F, K, -d, mu, V),
                                     exact_risk(F, pi[:, None, None]*np.eye(2), -d, mu, V)+1e-12)
        batch = sample_teacher_batch(g, theta, rng, replicas=size, draws=32)
        # Repeating the score array is inexpensive here, but no Fisher recomputation is needed.
        repeated = tuple(np.repeat(item, size, axis=0) for item in score)
        proposal = instrument.proposal(repeated, batch.states, batch.actions)
        error = proposal.mean(0)-mu[0]
        cov = np.cov(proposal, rowvar=False)
        se = np.sqrt(np.diag(V[0])/size)
        z = np.max(np.abs(error)/se)
        relative = np.linalg.norm(cov-V[0])/np.linalg.norm(V[0])
        if z > 7 or relative > 10/np.sqrt(size):
            raise ValueError(f"proposal Monte Carlo moment mismatch: {z}, {relative}")
        mle = []
        # The reference fits only where the unconstrained likelihood appears regular.
        for i in range(min(8, size)):
            loss = _FreshLoss.sample(g, TeacherBatch(batch.states[i:i+1], batch.actions[i:i+1]))

            def evaluate(point):
                val, grad, _ = loss.objective(point[None], a[None], np.zeros((1, 2, 2)))
                return val[0], grad[0]

            fit = minimize(evaluate, a, jac=True, method="BFGS", options={"gtol": 1e-9})
            _, grad, hessian = loss.objective(fit.x[None], a[None], np.zeros((1, 2, 2)))
            estimate = fit.x-a
            good_mle = (np.linalg.norm(grad) < 1e-7 and np.linalg.norm(fit.x) < 20
                        and np.linalg.eigvalsh(hessian).min() > 1e-7)
            mle.append(float(np.sqrt((estimate-proposal[i]) @ F[0] @ (estimate-proposal[i])))
                       if good_mle else None)
        bias = mu[0]-d
        checks.append({"anchor": a.tolist(), "displacement": d.tolist(),
                       "max_mean_error_se": float(z), "relative_covariance_mc_error": float(relative),
                       "fisher_bias": float(np.sqrt(bias@F[0]@bias)),
                       "fresh_rms_fisher_noise": float(np.sqrt(np.trace(F[0]@V[0]))),
                       "nominal_noise_relative_error": float(np.linalg.norm(V-inverse/32.)
                                                             /np.linalg.norm(inverse/32.)),
                       "mle_regular": sum(v is not None for v in mle),
                       "mle_unverified": sum(v is None for v in mle),
                       "mle_fisher_distances": mle})
    assert matched_alignment(2, 1/16, 1/8) == .8125
    assert matched_alignment(16, 1/16, 1/8) == .375
    return {"checks": checks, "batch_size": 32, "monte_carlo_batches_per_point": size,
            "alignment_thresholds": [.8125, .375]}
