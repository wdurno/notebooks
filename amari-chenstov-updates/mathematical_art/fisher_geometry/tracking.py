"""Phase 3B: paired likelihood fits and a lagged full Fisher update."""

from dataclasses import dataclass

import numpy as np

from .exact import FixedBankGeometry, _array, _logp


def spiral(time, *, radius=1.37, angle=3.68, decay=2.15, frequency=1.68):
    """Teacher or fluid path evaluated in its own clock."""
    time = _array(time)
    phase = angle + 2 * np.pi * frequency * time
    return (radius * np.exp(-decay * time))[..., None] * np.stack(
        (np.cos(phase), np.sin(phase)), axis=-1
    )


@dataclass(frozen=True)
class TeacherBatch:
    """Independent observed states and actions, shaped (replica, draws)."""

    states: np.ndarray
    actions: np.ndarray


def sample_teacher_batch(geometry, teacher, rng, *, replicas=13, draws=32):
    if min(replicas, draws) < 1:
        raise ValueError("need positive replica and batch sizes")
    states = rng.choice(len(geometry.weights), size=(replicas, draws), p=geometry.weights)
    cdf = np.cumsum(geometry.probabilities(teacher), axis=-1)[states]
    actions = (rng.random(states.shape)[..., None] > cdf[..., :-1]).sum(axis=-1)
    return TeacherBatch(states, actions)


@dataclass
class _FreshLoss:
    geometry: FixedBankGeometry
    logits: np.ndarray
    contrast: np.ndarray
    indicator: np.ndarray
    target: np.ndarray
    weights: np.ndarray

    @classmethod
    def sample(cls, geometry, batch):
        states, actions = np.asarray(batch.states), np.asarray(batch.actions)
        if (states.ndim != 2 or states.shape != actions.shape or min(states.shape) < 1
                or not np.issubdtype(states.dtype, np.integer)
                or not np.issubdtype(actions.dtype, np.integer)
                or ((states < 0) | (states >= len(geometry.logits))).any()
                or ((actions < 0) | (actions >= geometry.logits.shape[1])).any()):
            raise ValueError("expected valid (replica, draws) state and action indices")
        target = np.eye(geometry.logits.shape[1])[actions]
        return cls(geometry, geometry.logits[states], geometry.contrast[states],
                   np.eye(3)[geometry.groups[states]], target,
                   np.full(states.shape, 1 / states.shape[1]))

    @classmethod
    def population(cls, geometry, teacher):
        return cls(geometry, geometry.logits[None], geometry.contrast[None],
                   np.eye(3)[geometry.groups][None],
                   geometry.probabilities(teacher)[None], geometry.weights[None])

    def objective(self, x, anchor, penalty, *, derivatives=True):
        u = (self.indicator @ self.geometry.offsets(x)[..., None])[..., 0]
        lp = _logp(self.logits + u[..., None] * self.contrast)
        move = x - anchor
        penalty_gradient = (penalty @ move[..., None])[..., 0]
        loss = -(self.weights[..., None] * self.target * lp).sum(axis=(-2, -1))
        loss += 0.5 * (move * penalty_gradient).sum(axis=-1)
        if not derivatives:
            return loss
        p = np.exp(lp)
        mean_h = (p * self.contrast).sum(axis=-1, keepdims=True)
        diff = ((p - self.target) * self.contrast).sum(axis=-1)
        var = (p * (self.contrast - mean_h)**2).sum(axis=-1)
        group_grad = np.einsum("rs,rsg->rg", self.weights * diff, self.indicator)
        group_hess = np.einsum("rs,rsg->rg", self.weights * var, self.indicator)
        d = self.geometry.offset_jacobian(x)
        dt = d.swapaxes(-1, -2)
        grad = (dt @ group_grad[..., None])[..., 0] + penalty_gradient
        hess = dt @ (group_hess[..., None] * d) + penalty
        hess[:, 0, 1] += self.geometry.kappa * group_grad[:, 2]
        hess[:, 1, 0] += self.geometry.kappa * group_grad[:, 2]
        return loss, grad, hess


@dataclass(frozen=True)
class FitResult:
    point: np.ndarray
    objective_start: np.ndarray
    objective_end: np.ndarray
    gradient_norm: np.ndarray
    iterations: np.ndarray
    hessian_shift: np.ndarray
    status: np.ndarray


def _fit(fresh, anchor, archive, pi, *, max_iterations, gradient_tolerance):
    n = len(anchor)
    x = anchor.copy()
    penalty = archive * ((1 - pi) / pi if pi else 0.0)
    start = fresh.objective(x, anchor, penalty, derivatives=False)
    shifts = np.zeros(n)
    iterations = np.zeros(n, dtype=np.int64)
    if pi == 0:
        return FitResult(x, start, start.copy(), np.full(n, np.nan), iterations,
                         shifts, np.full(n, "pi-zero", dtype="U12"))
    stalled = np.zeros(n, dtype=bool)
    for _ in range(max_iterations):
        loss, grad, hess = fresh.objective(x, anchor, penalty)
        norm = np.linalg.norm(grad, axis=-1)
        active = (norm > gradient_tolerance) & ~stalled
        if not active.any():
            break
        # Safeguard the Newton direction only; optimize the original objective.
        shift = np.maximum(0, 1e-8 - np.linalg.eigvalsh(hess)[:, 0])
        shifts[active] = np.maximum(shifts[active], shift[active])
        iterations += active
        step = np.linalg.solve(hess + shift[:, None, None] * np.eye(2), -grad[..., None])[..., 0]
        step /= np.maximum(1.0, np.linalg.norm(step, axis=-1, keepdims=True))
        slope = (grad * step).sum(axis=-1)
        alpha = np.ones(n)
        for _ in range(25):
            trial = x + alpha[:, None] * step
            val, trial_gradient, _ = fresh.objective(trial, anchor, penalty)
            roundoff = 4 * np.finfo(float).eps * np.maximum(1.0, np.abs(loss))
            near_stationary = ((np.linalg.norm(trial_gradient, axis=-1) <= gradient_tolerance)
                               & (val <= loss + roundoff))
            accept = active & ((val <= loss + 1e-4 * alpha * slope) | near_stationary)
            x[accept] = trial[accept]
            active &= ~accept
            if not active.any():
                break
            alpha *= 0.5
        stalled |= active
    end, grad, _ = fresh.objective(x, anchor, penalty)
    norms = np.linalg.norm(grad, axis=-1)
    accepted = np.isfinite(end) & (norms <= gradient_tolerance)
    status = np.where(accepted, "converged", np.where(stalled, "line-search", "iteration"))
    # A failed solve is a hold, not an unlabeled partial update. Norms retain
    # the failed candidate's stationarity diagnostic.
    x[~accepted] = anchor[~accepted]
    return FitResult(x, start, np.where(accepted, end, start), norms, iterations, shifts, status)


def fit_teacher_batch(geometry, anchor, archive, pi, *, batch=None, teacher=None,
                      max_iterations=30, gradient_tolerance=1e-8):
    """Numerically fit a recorded batch, or use exact expected NLL with teacher=."""
    if (batch is None) == (teacher is None):
        raise ValueError("supply exactly one of a sampled batch or a population teacher")
    if not 0 <= pi < 1 or max_iterations < 1 or not gradient_tolerance > 0:
        raise ValueError("need a weight in [0,1), positive iterations and tolerance")
    anchor = np.atleast_2d(_array(anchor))
    fresh = _FreshLoss.sample(geometry, batch) if batch is not None else _FreshLoss.population(geometry, teacher)
    if anchor.shape != (len(fresh.logits), 2) or not np.isfinite(anchor).all():
        raise ValueError("anchors must be finite (replica,2) points")
    archive = np.broadcast_to(_array(archive), (len(anchor), 2, 2))
    return _fit(fresh, anchor, archive, pi, max_iterations=max_iterations,
                gradient_tolerance=gradient_tolerance)


@dataclass(frozen=True)
class ArchiveStep:
    matrix: np.ndarray
    exact: np.ndarray
    directional: np.ndarray
    raw_eigenvalues: np.ndarray
    clipped: np.ndarray
    relative_error: np.ndarray


def lagged_fisher(geometry, anchor, previous_anchor, previous_archive, pi, *, floor=1e-10):
    """Auxiliary LFU before new observations, with the last accepted move."""
    if not np.isfinite(floor) or floor < 0 or not 0 <= pi <= 1:
        raise ValueError("invalid LFU projection floor or adaptation weight")
    exact, change = geometry.fisher_directional(anchor, _array(anchor) - _array(previous_anchor))
    update = (1 - pi) * (previous_archive + change) + pi * exact
    raw = 0.5 * (update + update.swapaxes(-1, -2))
    eig, vec = np.linalg.eigh(raw)
    clipped = (eig < floor).sum(axis=-1)
    projected = (vec * np.maximum(eig, floor)[..., None, :]) @ vec.swapaxes(-1, -2)
    used = np.where((clipped > 0)[..., None, None], projected, raw)
    denom = np.linalg.norm(exact, axis=(-2, -1))
    rel = np.divide(np.linalg.norm(used - exact, axis=(-2, -1)), denom,
                    out=np.full_like(denom, np.nan), where=denom > 0)
    return ArchiveStep(used, exact, change, eig, clipped, rel)


@dataclass(frozen=True)
class TrackingResult:
    teacher: np.ndarray                  # (tick + 1, 2)
    paths: np.ndarray                    # (tick + 1, replica, 2)
    adaptation: np.ndarray               # (tick,)
    archive_method: str
    fits: FitResult                      # fields stacked on the tick axis
    archives: ArchiveStep                # pre-batch fields stacked on the tick axis
    teacher_kl: np.ndarray               # (tick + 1, replica), KL(teacher || learner)
    chart_lag: np.ndarray                # Euclidean norm in adapter coordinates


def track_teacher(geometry, *, teacher=None, method="exact", pi=0.05, seed=0,
                  replicas=13, draws=32, floor=1e-10, max_iterations=30,
                  gradient_tolerance=1e-8):
    """Run a closed loop; exact and LFU use identical observations with the same seed.

    Method 'population' fits exact expectations at its own anchor, with
    one trajectory and no sampled data. RNG draws never depend on outcomes.
    """
    if method not in ("exact", "lfu", "population") or min(replicas, draws) < 1:
        raise ValueError("unknown tracking method or empty sample")
    teacher = spiral(np.linspace(0, 1, 421)) if teacher is None else _array(teacher)
    if (teacher.ndim != 2 or teacher.shape[1] != 2 or len(teacher) < 2
            or not np.isfinite(teacher).all()):
        raise ValueError("teacher must be finite (tick+1,2) points")
    weights = np.broadcast_to(_array(pi), (len(teacher) - 1,)).copy()
    if not ((weights >= 0) & (weights < 1)).all():
        raise ValueError("adaptation weights must lie in [0,1)")
    if method == "population":
        replicas = 1
    rng = np.random.default_rng(seed)
    paths = np.empty((len(teacher), replicas, 2))
    paths[0] = teacher[0]
    steps, fits = [], []
    for k, weight in enumerate(weights):
        x = paths[k]
        if method == "lfu" and k > 0:
            step = lagged_fisher(geometry, x, paths[k - 1], steps[-1].matrix, weight, floor=floor)
        else:
            exact = geometry.fisher(x)
            step = ArchiveStep(exact, exact, np.zeros_like(exact), np.linalg.eigvalsh(exact),
                               np.zeros(replicas, dtype=np.int64), np.zeros(replicas))
        steps.append(step)
        fit = fit_teacher_batch(
            geometry, x, step.matrix, weight, max_iterations=max_iterations,
            gradient_tolerance=gradient_tolerance,
            **({"teacher": teacher[k + 1]} if method == "population" else {
                "batch": sample_teacher_batch(geometry, teacher[k + 1], rng, replicas=replicas, draws=draws)
            }),
        )
        paths[k + 1] = fit.point
        fits.append(fit)
    # Avoid retaining a large (time, replica, state, action) diagnostic array.
    kl = np.empty(paths.shape[:2])
    for start in range(0, len(paths), 32):
        sl = slice(start, start + 32)
        lp = geometry.log_prob(teacher[sl])[:, None]
        lq = geometry.log_prob(paths[sl])
        kl[sl] = (np.exp(lp) * (lp - lq) * geometry.weights[:, None]).sum(axis=(-2, -1))
    return TrackingResult(
        teacher, paths, weights, method,
        FitResult(*(np.stack([getattr(f, name) for f in fits]) for name in FitResult.__dataclass_fields__)),
        ArchiveStep(*(np.stack([getattr(a, name) for a in steps]) for name in ArchiveStep.__dataclass_fields__)),
        kl, np.linalg.norm(paths - teacher[:, None, :], axis=-1),
    )
