# Crosswind geometry API

These functions do not train a game policy, write artifacts, or select art
seeds. The caller supplies frozen effective logits, probe groups (0, 1, 2),
positive normalized probe weights, and optionally a per-action or per-state
contrast. Keep a separate probe identity for every bank and policy version.

```python
from mathematical_art.fisher_geometry import (
    FixedBankGeometry, coarsen_brownian, simulate_sde, spiral, track_teacher,
)
import numpy as np

geom = FixedBankGeometry(logits, groups, weights, kappa=0.9)
lift = geom.tabulate(bounds=(-2, 2))
vertices = lift.lift(chart_grid)  # chart_grid.shape == (rows, cols, 2)
fine = simulate_sde(geom, time=np.linspace(0, 1.25, 3841), seed=25)
coarse = simulate_sde(geom, time=fine.time[::2],
                      increments=coarsen_brownian(fine.increments))
teacher = spiral(np.linspace(0, 1, 421))
exact = track_teacher(geom, teacher=teacher, method="exact", seed=41)
lfu = track_teacher(geom, teacher=teacher, method="lfu", seed=41)
population = track_teacher(geom, teacher=teacher, method="population")
```

An SDE track has shape `(time, size, replica, 2)`; it has NaNs after
`stop_step` if stopped, and shares Brownian draws across the size axis.
Filter invalid segments before lifting. Integration does not use the spline
derivative as the Fisher. Expand the spline's **offset** bounds if a valid
path lies outside it; never clip. Use `lift.jacobian`, `geom.score_fisher`,
and independent differentiation of `geom.feature` to qualify a new bank.
`lift.contour` describes equal local change in predictions (the caller
chooses the radius).

Teacher results have parameter paths `(tick + 1, replica, 2)`, with pre-fit
archives and solver diagnostics on the `tick` axis. Both closed loops draw
the same observations when replica count, batch size, teacher, and seed
agree. For externally archived batches or a resumable campaign, compose
`sample_teacher_batch`, `fit_teacher_batch`, and `lagged_fisher` at tick
boundaries. No adaptation factor is applied a second time after fitting.
Pass a zero weight to record a hold. The recorded gradient norm on a
failed solve is from its last candidate (the accepted point stays at the
anchor). The LFU directional term differentiates the complete pullback,
and the raw eigenvalues precede any explicit archive projection.

```python
from mathematical_art.fisher_geometry import (
    build_endpoint_chart, categorical_feature, projection_diagnostics,
)

def feature(flat_theta):
    # A pure, torch.func-compatible operation on a fixed eval-mode model/bank.
    return categorical_feature(policy_logits(flat_theta, probes), weights)

view = build_endpoint_chart(feature, theta_endpoint, feature_history, rank=32)
path_in_view = view.project(feature_history)
other_path_in_same_view = view.project(other_feature_history)
diagnostics = projection_diagnostics(view, feature_history)
```

`feature_history` is flattened in the same state-major/action-minor order
as the feature closure. The endpoint must match that closure; the closure
must preserve dtype/device and differentiability. For rank sensitivity
rerun with rank 64 and inspect the singular residuals, supported modes and
`lift_residual`. The chart raises on insufficient tangent or late
movement rank instead of inventing a sheet. Reuse the fitted basis for all
replicas, refine the grid for distance-to-sheet checks, and use the
independent diagnostic bank with the **same parameter moves**. The grid
distance is in full prediction space, not in the plotted projection.
