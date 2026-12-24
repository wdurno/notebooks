"""Plan 22's frozen target-critic design, independent of learner and RNG updates."""

from dataclasses import dataclass
import math

import torch
from torch.func import functional_call


@dataclass(frozen=True)
class CriticCoordinates:
    x: torch.Tensor
    beta: torch.Tensor
    q1: torch.Tensor
    q2: torch.Tensor

    @property
    def q_min(self):
        return torch.minimum(self.q1, self.q2)

    @property
    def q_mean(self):
        return (self.q1 + self.q2) / 2

    @property
    def disagreement(self):
        return (self.q1 - self.q2).abs() / 2


@torch.no_grad()
def critic_coordinates(learner, states, actions):
    """Evaluate Fix 12's target critics over broadcastable state/action batches.

    `x @ beta` reconstructs the average at the anchor (up to roundoff), not
    the minimum. A local affine prediction subtracts the anchored disagreement.
    """
    coordinates, target = learner.coordinates, learner.target
    params = coordinates.parameters(target)
    states = torch.as_tensor(states, dtype=target.dtype, device=target.device)
    actions = torch.as_tensor(actions, dtype=target.dtype, device=target.device)
    if states.ndim < 1 or actions.ndim < 1 or actions.shape[-1] != 7:
        raise ValueError("expected state features and seven action logits")
    leading = torch.broadcast_shapes(states.shape[:-1], actions.shape[:-1])
    inputs = torch.cat((states.expand(*leading, -1), actions.expand(*leading, -1)), dim=-1)
    hidden, predictions, weights, biases = [], [], [], []
    for name in ("q1", "q2"):
        critic = getattr(coordinates.heads, name)
        first = {k.removeprefix(f"{name}.0."): v for k, v in params.items()
                 if k.startswith(f"{name}.0.")}
        last = {k.removeprefix(f"{name}.2."): v for k, v in params.items()
                if k.startswith(f"{name}.2.")}
        h = critic[1](functional_call(critic[0], first, (inputs,), strict=False))
        if h.shape[-1] != 12:
            raise ValueError("Plan 22 expects two width-12 critic outputs")
        q = functional_call(critic[2], last, (h,), strict=False).squeeze(-1)
        # Preserve the actual target forward; fold STM only in the affine chart.
        weight = last["ltm.weight"].double()
        if "stm.A" in last:
            weight = weight + critic[2].stm.scale * (last["stm.B"].double() @ last["stm.A"].double())
        hidden.append(h.double() / 2)
        predictions.append(q.double())
        weights.append(weight.flatten())
        biases.append(last["ltm.bias"].double() / 2)
    x = torch.cat((torch.ones_like(hidden[0][..., :1]), *hidden), dim=-1)
    beta = torch.cat((biases[0] + biases[1], *weights))
    if not (torch.isfinite(inputs).all() and torch.isfinite(x).all()
            and torch.isfinite(beta).all() and torch.isfinite(torch.stack(predictions)).all()):
        raise ValueError("nonfinite target critic coordinates")
    return CriticCoordinates(x, beta, *predictions)


def _double(value, device=None):
    return torch.as_tensor(value, dtype=torch.float64, device=device).detach()


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")


def _positive_variance(variance, shape, device):
    value = _double(variance, device)
    if not (torch.isfinite(value).all() and (value > 0).all()):
        raise ValueError("observation variances must be finite and positive")
    return torch.broadcast_to(value, shape)


@dataclass(frozen=True)
class LocalPrecision:
    matrix: torch.Tensor
    cholesky: torch.Tensor
    condition: torch.Tensor
    relative_residual: torch.Tensor
    jitter: float = 0.

    def whiten(self, rows):
        """Return rows transformed by L^-1, where precision = L L^T."""
        rows = _double(rows, self.cholesky.device)
        return torch.linalg.solve_triangular(self.cholesky, rows.mT, upper=False).mT

    def solve(self, rows):
        """Apply the working covariance to row vectors, without forming it."""
        rows = _double(rows, self.cholesky.device)
        return torch.cholesky_solve(rows.mT, self.cholesky).mT


def local_precision(replay_x, *, variance=16., prior_precision=1 / 16, replay_ids=None):
    """Build precision from [..., records, coordinates] of distinct admitted rows.

    Replay admission and anchor refresh are the caller's responsibility. For
    one buffer, pass its IDs to reject duplicate visits without merging equal x.
    An unrepresentable positive prior is an error, not evidence or silent jitter.
    """
    rows = _double(replay_x)
    if rows.ndim < 2 or rows.shape[-1] == 0:
        raise ValueError("expected replay rows with a nonempty coordinate axis")
    if replay_ids is not None:
        ids = replay_ids.tolist() if isinstance(replay_ids, torch.Tensor) else tuple(replay_ids)
        if rows.ndim != 2 or len(ids) != rows.shape[-2] or len(set(ids)) != len(ids):
            raise ValueError("expected distinct admitted replay IDs for one buffer")
    if not math.isfinite(prior_precision) or prior_precision <= 0:
        raise ValueError("prior precision must be finite and positive")
    _finite(rows, "replay coordinates")
    noise = _positive_variance(variance, rows.shape[:-1], rows.device)
    scaled = rows / noise.sqrt().unsqueeze(-1)
    gram = scaled.mT @ scaled
    matrix = gram / 2 + gram.mT / 2 + prior_precision * torch.eye(
        rows.shape[-1], dtype=rows.dtype, device=rows.device)
    _finite(matrix, "working precision")
    factor, info = torch.linalg.cholesky_ex(matrix)
    if (info != 0).any():
        raise ValueError("working precision is not numerically positive definite")
    eigenvalues = torch.linalg.eigvalsh(matrix)
    condition = eigenvalues[..., -1] / eigenvalues[..., 0]
    residual = ((factor @ factor.mT - matrix).abs().amax(dim=(-2, -1))
                / matrix.abs().amax(dim=(-2, -1)))
    if (eigenvalues[..., 0] <= 0).any():
        raise ValueError("working precision has a nonpositive numerical eigenvalue")
    _finite(condition, "precision condition number")
    _finite(residual, "precision factor residual")
    if (residual > 64 * rows.shape[-1] * torch.finfo(rows.dtype).eps).any():
        raise ValueError("working precision Cholesky residual exceeds roundoff tolerance")
    return LocalPrecision(matrix, factor, condition, residual)


def knowledge_gradient(gaps, delta):
    """Exact E[(m + delta*Z)_+] - (m)_+ for standard normal Z and delta >= 0."""
    scale = _double(delta)
    gaps, scale = torch.broadcast_tensors(_double(gaps, scale.device).abs(), scale)
    _finite(gaps, "contrast gaps")
    if not (torch.isfinite(scale).all() and (scale >= 0).all()):
        raise ValueError("contrast update SD must be finite and nonnegative")
    z = gaps / torch.where(scale > 0, scale, 1.)
    live = (scale > 0) & (z < 60.)  # Even max float64 scale underflows beyond this.
    z = torch.where(live, z, 0.)
    center = z < 8.
    u = torch.where(center, z, 0.)
    central_factor = 1 - u * math.sqrt(math.pi / 2) * torch.special.erfcx(u / math.sqrt(2))
    # Mills' continued fraction gives 1 - z*R(z) without tail cancellation.
    t = torch.where(center, 8., z)
    fraction = torch.zeros_like(t)
    for k in range(14, 0, -1):
        fraction = k / (t + fraction)
    factor = torch.where(center, central_factor, fraction / (t + fraction))
    if not (factor > 0).all():
        raise ValueError("invalid Gaussian knowledge gradient factor")
    log_gain = (torch.where(live, scale, 1.).log() - z.square() / 2
                - math.log(2 * math.pi) / 2 + factor.log())
    return torch.where(live, log_gain.exp(), 0.)


@dataclass(frozen=True)
class CandidateScores:
    v: torch.Tensor
    c: torch.Tensor
    variance_reduction: torch.Tensor
    knowledge_gain: torch.Tensor
    contrast_variance: torch.Tensor
    candidate_leverage: torch.Tensor
    max_variance_excess: torch.Tensor


def score_candidates(precision, candidate_x, contrasts, gaps, weights, *, variance=16.):
    """Score [..., proposals, coordinates] against [..., contrasts, coordinates]."""
    device = precision.cholesky.device
    x, c = _double(candidate_x, device), _double(contrasts, device)
    dim = precision.cholesky.shape[-1]
    if any(a.ndim < 2 or a.shape[-1] != dim or a.shape[-2] == 0 for a in (x, c)):
        raise ValueError("expected nonempty candidate and contrast banks in the precision chart")
    _finite(x, "candidate coordinates")
    _finite(c, "contrast coordinates")
    gaps = torch.broadcast_to(_double(gaps, device), c.shape[:-1])
    w = torch.broadcast_to(_double(weights, device), c.shape[:-1])
    if not (torch.isfinite(w).all() and (w >= 0).all()
            and torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), rtol=1e-7, atol=0.)):
        raise ValueError("contrast weights must be nonnegative and sum to one")
    noise = _positive_variance(variance, x.shape[:-1], device)
    candidate, contrast = precision.whiten(x), precision.whiten(c)
    leverage = candidate.square().sum(-1)
    v = contrast.square().sum(-1)
    _finite(leverage, "candidate leverage")
    _finite(v, "contrast variance")
    normalized = candidate / torch.hypot(noise.sqrt(), leverage.sqrt()).unsqueeze(-1)
    reduction = (normalized @ contrast.mT).square()
    _finite(reduction, "contrast variance reduction")
    excess = reduction - v.unsqueeze(-2)
    tolerance = (64 * dim * torch.finfo(v.dtype).eps) * v.unsqueeze(-2)
    if (reduction < 0).any() or (excess > tolerance).any():
        raise ValueError("contrast variance reduction is outside its theoretical bounds")
    reduction = torch.minimum(reduction, v.unsqueeze(-2))
    gain = knowledge_gradient(gaps.unsqueeze(-2), reduction.sqrt())
    return CandidateScores((reduction * w.unsqueeze(-2)).sum(-1), (gain * w.unsqueeze(-2)).sum(-1),
                           reduction, gain, v, leverage, excess.clamp_min(0).amax(dim=(-2, -1)))


def _proposal_inputs(scores, allowed, baseline):
    s = _double(scores)
    if s.ndim == 0 or s.shape[-1] == 0:
        raise ValueError("expected a nonempty proposal axis")
    mask = (torch.ones_like(s, dtype=torch.bool) if allowed is None else
            torch.broadcast_to(torch.as_tensor(allowed, dtype=torch.bool, device=s.device), s.shape))
    b = torch.ones_like(s) if baseline is None else torch.broadcast_to(_double(baseline, s.device), s.shape)
    b = torch.where(mask, b, 0.)
    largest = b.amax(dim=-1, keepdim=True)
    if not (torch.isfinite(b).all() and (b >= 0).all() and (largest > 0).all()):
        raise ValueError("each proposal set needs positive, finite allowed baseline mass")
    b = b / largest
    b = b / b.sum(dim=-1, keepdim=True)
    s = torch.where(b > 0, s, 0.)
    _finite(s, "supported proposal scores")
    return s, b


def _tilt(baseline, k, strength):
    supported = baseline > 0
    highest = torch.where(supported, k, -torch.inf).amax(dim=-1, keepdim=True)
    shift = strength * torch.where(supported, k - highest, 0.)
    unnormalized = baseline * shift.exp()
    p = unnormalized / unnormalized.sum(dim=-1, keepdim=True)
    return torch.where((shift == 0).all(dim=-1, keepdim=True), baseline, p)


def proposal_probabilities(scores, scale, strength, tilt, *, allowed=None, baseline=None):
    """Tilt finite proposal selection weights; zeros/masked rows stay excluded."""
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(strength) and strength >= 0
            and math.isfinite(tilt) and 0 <= tilt <= 1):
        raise ValueError("invalid proposal scale, strength or tilt")
    s, b = _proposal_inputs(scores, allowed, baseline)
    return _tilt(b, (s / scale).clamp(0., 1.), tilt * strength)


def _distribution(value, name, device=None):
    p = _double(value, device)
    if (p.ndim == 0 or p.shape[-1] == 0 or not torch.isfinite(p).all() or (p < 0).any()
            or not torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), rtol=1e-7, atol=0.)):
        raise ValueError(f"{name} must contain normalized probability rows")
    return p


def select_proposal(probabilities, uniform):
    """Choose one proposal index by inverse CDF using caller-supplied uniforms."""
    p = _distribution(probabilities, "proposal probabilities")
    u = torch.broadcast_to(_double(uniform, p.device), p.shape[:-1])
    if not ((u >= 0) & (u < 1)).all():
        raise ValueError("selection uniforms must lie in [0, 1)")
    cdf = p.cumsum(-1)
    cdf = cdf / cdf[..., -1:]
    return torch.searchsorted(cdf.contiguous(), u.unsqueeze(-1).contiguous(), right=True).squeeze(-1)


def _kl(p, b):
    # Sum p*log(p/b) - p + b, evaluating near-equal terms by series.
    safe_b = torch.where(b > 0, b, 1.)
    diff = p - b
    near = diff.abs() < 1e-3 * b
    d = torch.where(near, diff, 0.) / safe_b
    small = b * d.square() * (1 / 2 + d * (-1 / 6 + d * (1 / 12 - d / 20)))
    regular = p * (torch.where(p > 0, p, 1.).log() - safe_b.log()) - diff
    return torch.where(near, small, regular).sum(-1)


def proposal_kl(probabilities, baseline):
    """Conditional finite-set KL to a normalized baseline, in nats per decision."""
    p = _distribution(probabilities, "proposal probabilities")
    b = _distribution(baseline, "baseline probabilities", p.device)
    return torch.where(((p > 0) & (b == 0)).any(dim=-1), torch.inf, _kl(p, b))


@dataclass(frozen=True)
class TiltCalibration:
    scale: float
    strength: float
    mean_kl: float
    max_mean_kl: float
    degenerate: bool


@dataclass(frozen=True)
class Calibration:
    v: TiltCalibration
    c: TiltCalibration
    matched: bool
    target_mean_kl: float | None


def calibrate_tilts(v_scores, c_scores, *, allowed=None, baseline=None, quantile=.95,
                    max_strength=math.log(4), kl_cap=.05, degenerate_kl=1e-10):
    """Match mean full-tilt KL on identical cached [decision, proposal] sets."""
    if not (0 <= quantile <= 1 and math.isfinite(max_strength) and max_strength > 0
            and math.isfinite(kl_cap) and kl_cap >= 0
            and math.isfinite(degenerate_kl) and degenerate_kl >= 0):
        raise ValueError("invalid calibration quantile or cap")
    v, b = _proposal_inputs(v_scores, allowed, baseline)
    raw_c = _double(c_scores, v.device)
    if v.ndim != 2 or not len(v) or raw_c.shape != v.shape:
        raise ValueError("calibration requires identical nonempty decision and proposal axes")
    c = torch.where(b > 0, raw_c, 0.)
    _finite(c, "supported C scores")

    def prepare(s):
        positive = s[s > 0]
        # The scale is irrelevant for a rule with no positive score.
        scale = float(torch.quantile(positive, quantile)) if positive.numel() else 1.
        k = (s / scale).clamp(0., 1.)
        return scale, k, float(_kl(_tilt(b, k, max_strength), b).mean())

    rules = prepare(v), prepare(c)
    matched = all(limit > degenerate_kl for _, _, limit in rules)
    common = min(kl_cap, *(limit for _, _, limit in rules)) if matched else None

    def fit(scale, k, limit):
        target = min(kl_cap, limit) if common is None else common
        if target <= 0:
            strength = 0.
        elif target >= limit:
            strength = max_strength
        else:
            lo, hi = 0., max_strength
            for _ in range(48):
                mid = lo + (hi - lo) / 2
                if float(_kl(_tilt(b, k, mid), b).mean()) > target:
                    hi = mid
                else:
                    lo = mid
            strength = lo
        achieved = float(_kl(_tilt(b, k, strength), b).mean())
        return TiltCalibration(scale, strength, achieved, limit, limit <= degenerate_kl)

    return Calibration(*(fit(*rule) for rule in rules), matched, common)
