"""Plan 24 D: fit a conditioned primitive combiner, then freeze it.

The two controllers in each public context have already been trained. The
offline stage fits an interpolator to synthetic action blends from those
controllers, not to owner rewards or to returns. For prescribed weight w the
unconstrained target minimizes (1-w)||u-u0||^2 + w||u-u1||^2. The shared
actuator projection makes the blend executable, including when crossing
between forward and reverse. No claim is made that blends optimize actual
multi-objective returns or that the primitives span new driving skills.

Online, only a small three-objective memory changes. A bounded, recency-
weighted likelihood of executed takeovers estimates one weight per public
context. Ordinary driving rewards, rejected proposals and latent actions are
not preference labels. Capture/receipt provenance belongs to the caller.
"""

import math
from collections.abc import Iterable

import torch

from .phase3_types import Frame, Transition, project


TASKS = ("stop", "passage", "dock")
_TASK_INDEX = {task: i for i, task in enumerate(TASKS)}
_KNOTS = torch.linspace(0., 1., 9, dtype=torch.float64)
_WEIGHTS = torch.linspace(0., 1., 65, dtype=torch.float64)
_MEMORY_DECAY = .93
_EVIDENCE_CAP = 4.
_ARCHIVE_VERSION = 1


def _controls(frame: Frame) -> torch.Tensor:
    raw = frame.controls.detach().to(device="cpu", dtype=torch.float64)
    if raw.shape != (2, 2) or not bool(raw.isfinite().all()):
        raise ValueError("Expected two finite normalized primitive controls")
    valid = project(raw)
    if not torch.allclose(raw, valid, atol=1e-6, rtol=0.):
        raise ValueError("Primitive controls must belong to the shared action space")
    return valid


def build_policy(prior: Iterable[Frame | Transition]) -> dict[str, torch.Tensor]:
    """Fit using pre-owner primitive controls at current frames only.

    The per-task fit is a one-coefficient least-squares problem at each knot.
    With exact synthetic mixes its solution is the prescribed weight wherever
    the prior supports that fit. Unidentified tasks retain the analytic blend
    and are flagged, rather than counted as having demonstrated controllability.
    RMS endpoint contrast sets an action-disagreement scale, not a statistical
    estimate of teacher noise. Do not include held-out or owner trajectories.
    """
    count = torch.zeros(len(TASKS), dtype=torch.long)
    informative = torch.zeros_like(count)
    contrasts = [[] for _ in TASKS]
    for item in prior:
        frame = item.obs if isinstance(item, Transition) else item
        i = _TASK_INDEX[frame.task]
        controls = _controls(frame)
        count[i] += 1
        contrasts[i].append(controls)

    blend = _KNOTS.repeat(len(TASKS), 1)
    scale = torch.full((len(TASKS), 2), .12, dtype=torch.float64)
    mse = torch.zeros(len(TASKS), dtype=torch.float64)
    for i, rows in enumerate(contrasts):
        if not rows:
            continue
        a, b = torch.stack(rows).unbind(1)
        delta = b - a
        energy = delta.square().sum()
        informative[i] = (delta.norm(dim=1) > .02).sum()
        if float(energy) <= 1e-12:
            continue
        target = torch.lerp(a[:, None, :], b[:, None, :], _KNOTS[None, :, None])
        fitted = ((target - a[:, None, :]) * delta[:, None, :]).sum((0, 2)) / energy
        # This branch is exact at the endpoints even after a portable reload.
        fitted = fitted.clamp(0., 1.).cummax(0).values
        fitted[0], fitted[-1] = 0., 1.
        blend[i] = fitted
        mse[i] = (a[:, None, :] + fitted[None, :, None] * delta[:, None, :] - target).square().mean()
        scale[i] = (.25 * delta.square().mean(0).sqrt()).clamp(.12, .35)
    return dict(blend=blend, scale=scale, prior_frames=count,
                informative_prior_frames=informative, fit_mse=mse)


def _copy_policy(policy: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    shapes = {"blend": (3, 9), "scale": (3, 2), "prior_frames": (3,),
              "informative_prior_frames": (3,), "fit_mse": (3,)}
    if set(policy) != set(shapes):
        raise ValueError("Invalid objective policy fields")
    artifact = {name: value.detach().cpu().clone() for name, value in policy.items()}
    if any(value.shape != shapes[name] or not bool(value.isfinite().all())
           for name, value in artifact.items()):
        raise ValueError("Invalid objective policy tensors")
    blend, scale = artifact["blend"], artifact["scale"]
    if (bool((scale <= 0).any()) or bool((blend.diff(dim=-1) < 0).any())
            or not bool((blend[:, 0] == 0).all()) or not bool((blend[:, -1] == 1).all())):
        raise ValueError("Objective policy must preserve monotonicity and exact endpoints")
    return artifact


class Objective:
    """Frozen D policy plus a private-to-this-history, CPU preference memory."""

    def __init__(self, device, seed, prior=(), *, policy=None, strength=1.):
        # No stochastic exploration, training updates, or device transfers
        # on the decision path. The common constructor still accepts these.
        del device, seed
        self.strength = float(strength)
        if not math.isfinite(self.strength) or self.strength < 0.:
            raise ValueError("Objective evidence strength must be finite and nonnegative")
        self._policy = _copy_policy(build_policy(prior) if policy is None else policy)
        self._grid_blend = self._blend(_WEIGHTS)
        self._log_prior = -.25 * _WEIGHTS.square()
        self._evidence = torch.zeros_like(self._grid_blend)
        # delivered, used, indistinguishable, outside the mixture family
        self._counts = torch.zeros((len(TASKS), 4), dtype=torch.long)

    def _blend(self, weight: torch.Tensor) -> torch.Tensor:
        position = weight * (_KNOTS.numel() - 1)
        left = position.long().clamp(max=_KNOTS.numel() - 2)
        gains = self._policy["blend"]
        return torch.lerp(gains[:, left], gains[:, left + 1], position - left)

    def conditioned_control(self, frame: Frame, objective_weight: float) -> torch.Tensor:
        """Evaluate the frozen policy at an explicit weight for development audits."""
        weight = float(objective_weight)
        if not 0. <= weight <= 1.:
            raise ValueError("Objective weight must lie in [0, 1]")
        gains = self._blend(_WEIGHTS.new_tensor(weight))
        a, b = _controls(frame)
        return project(torch.lerp(a, b, gains[_TASK_INDEX[frame.task]])).float()

    def _selected(self, i: int) -> int:
        return int((self._evidence[i] + self._log_prior).argmax())

    def act(self, frame: Frame, *, explore: bool) -> torch.Tensor:
        del explore
        i = _TASK_INDEX[frame.task]
        a, b = _controls(frame)
        return project(torch.lerp(a, b, self._grid_blend[i, self._selected(i)])).float()

    def observe(self, transition: Transition) -> None:
        if not transition.coached:
            return
        frame = transition.obs
        i = _TASK_INDEX[frame.task]
        a, b = _controls(frame)
        issued = transition.action.detach().to(device="cpu", dtype=torch.float64)
        if (issued.shape != (2,) or not bool(issued.isfinite().all())
                or not torch.allclose(issued, project(issued), atol=1e-6, rtol=0.)):
            raise ValueError("Coached transition requires its executed normalized control")
        counts = self._counts[i]
        counts[0] += 1
        scale = self._policy["scale"][i]
        if float(((b - a) / scale).square().sum()) < .04:
            counts[2] += 1
            return

        predictions = project(torch.lerp(a, b, self._grid_blend[i, :, None]))
        error = ((issued - predictions) / scale).square().sum(dim=-1)
        if float(error.min()) > 9.:
            counts[3] += 1
            return
        if self.strength == 0.:
            return
        # Relative likelihood preserves the maximizer; bounded event weight
        # and decay prevent a long early takeover from locking the objective.
        relative = -.5 * (error - error.min())
        influence = min(self.strength, _EVIDENCE_CAP / max(float(-relative.min()), 1e-12))
        self._evidence[i].mul_(_MEMORY_DECAY).add_(relative, alpha=influence)
        self._evidence[i].sub_(self._evidence[i].max())
        counts[1] += 1

    def reset_episode(self) -> None:
        """No transient dialogue, hidden states, or exploratory noise to reset."""

    def stats(self) -> dict:
        return dict(policy="fitted_primitive_action_combiner", policy_frozen=True,
                    strength=self.strength, passive_exploration=True,
                    tasks={task: dict(weight=float(_WEIGHTS[self._selected(i)]),
                                      prior_frames=int(self._policy["prior_frames"][i]),
                                      informative_prior_frames=int(self._policy["informative_prior_frames"][i]),
                                      fit_mse=float(self._policy["fit_mse"][i]),
                                      coached=int(self._counts[i, 0]), evidence_updates=int(self._counts[i, 1]),
                                      weak_contrast=int(self._counts[i, 2]), out_of_family=int(self._counts[i, 3]))
                           for i, task in enumerate(TASKS)})

    def state_dict(self) -> dict:
        return dict(version=_ARCHIVE_VERSION, strength=self.strength,
                    policy=_copy_policy(self._policy), evidence=self._evidence.clone(),
                    counts=self._counts.clone())

    def load_state_dict(self, state: dict) -> None:
        if state["version"] != _ARCHIVE_VERSION or state["strength"] != self.strength:
            raise ValueError("Objective checkpoint version or strength mismatch")
        policy = _copy_policy(state["policy"])
        if any(not torch.equal(value, self._policy[key]) for key, value in policy.items()):
            raise ValueError("Objective checkpoint uses a different frozen policy")
        evidence, counts = state["evidence"].detach().cpu(), state["counts"].detach().cpu()
        if (evidence.shape != self._evidence.shape or not bool(evidence.isfinite().all())
                or counts.shape != self._counts.shape or counts.dtype != self._counts.dtype
                or bool((counts < 0).any()) or bool((counts[:, 1:].sum(-1) > counts[:, 0]).any())):
            raise ValueError("Invalid objective checkpoint memory")
        self._evidence.copy_(evidence)
        self._counts.copy_(counts)
