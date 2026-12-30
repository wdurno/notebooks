"""Synthetic mathematical fixtures, not a Plan 25 gain experiment."""

import numpy as np


def test_fixed_anchor_matrix_blend_and_axis_threshold():
    rng = np.random.default_rng(808)
    for r in (2, 3, 8, 16):
        for _ in range(8):
            raw = rng.normal(size=(r, r))
            f = raw.T @ raw / r + .3*np.eye(r)
            q, beta, s = 1/32, 1/32, 1/8
            c = q + beta
            direction = rng.normal(size=r)
            direction *= np.sqrt(s/(direction @ f @ direction))
            identity = np.eye(r)
            fi = np.linalg.solve(f, identity)
            a, b = q*fi + np.outer(direction, direction), beta*fi
            gain = np.linalg.solve(a+b, a).T
            metric_projector = np.outer(direction, f @ direction) / s
            across, along = q/c, (q+s)/(c+s)
            expected = across*identity + (along-across)*metric_projector
            np.testing.assert_allclose(gain, expected, atol=3e-14)

            new_penalty = (beta/q)*(f - np.outer(f @ direction, f @ direction)/(q+s))
            np.testing.assert_allclose(np.linalg.solve(f + new_penalty, f), gain, atol=3e-14)

            def risk(k):
                h = identity-k
                return np.trace(f @ (h @ a @ h.T + k @ b @ k.T))

            nominal = ((r*q+s)/(r*c+s)) * identity
            excess = (r-1)*beta**2*s**2 / (c*(c+s)*(r*c+s))
            np.testing.assert_allclose(risk(nominal)-risk(gain), excess, atol=3e-14)
            threshold = 1-(r-1)*c*(c+s) / ((r*c+s)*(2*c+s))
            if r in (2, 16):
                assert threshold == {2: .8125, 16: .375}[r]

            other = rng.normal(size=r)
            other *= np.sqrt(s/(other @ f @ other))
            wrong_gain = across*identity + (along-across)*np.outer(other, f @ other) / s
            squared_cosine = (direction @ f @ other / s)**2
            assert (risk(wrong_gain) < risk(nominal)) == (squared_cosine > threshold)
