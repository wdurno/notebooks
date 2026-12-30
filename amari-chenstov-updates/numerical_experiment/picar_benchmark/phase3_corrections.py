"""Phase 3 B/E: supervised corrections versus a fixed physical settings policy.

The runner is responsible for verifying capture and execution receipts before
setting ``coached``. These learners never use reward or latent actions as labels.
Candidate index zero is the generic default (near, left, near respectively).
"""

from dataclasses import asdict, dataclass
from math import isfinite

import torch
from torch.nn import functional as F

from .phase3_types import Frame, Transition, project


TASKS = ("stop", "passage", "dock")
FEATURE_DIM = 2 * 96 + 1


def _executed_label(row: Transition) -> bool:
    """Reject inconsistent transitions; do not repair labels by clipping them."""
    a = row.action
    return (row.obs.task in TASKS and row.obs.task == row.next_obs.task
            and isfinite(row.obs.elapsed_s) and isfinite(row.next_obs.elapsed_s)
            and 0 <= row.obs.elapsed_s < row.next_obs.elapsed_s
            and a.shape == (2,) and a.is_floating_point()
            and bool(torch.isfinite(a).all())
            and bool(torch.allclose(a, project(a), atol=1e-6, rtol=0.)))


class Corrections:
    """HG-DAgger-style deterministic control imitation, without uncertainty gating.

    The sealed skills supply the initial control and a candidate-contrast
    direction. A zero-initialized, task-specific linear motor head adjusts both
    the contrast and each actuator. The supervised target is the executed pair,
    not an inferred skill/action label. The frozen skills are the entire prior;
    no extra prior examples are trained or mixed in this default configuration.
    """

    def __init__(self, device, seed, prior=(), *, lr=.25):
        if not isfinite(lr) or lr <= 0:
            raise ValueError("Imitation learning rate must be finite and positive")
        self.lr = float(lr)
        self.device = torch.device(device)
        self.weights = torch.zeros(len(TASKS), 3, FEATURE_DIM, device=self.device)
        self.labels = dict.fromkeys(TASKS, 0)
        self.observed = self.rejected = 0

    def _predict(self, frame, weights):
        feature = F.normalize(frame.features.detach().to(self.device, self.weights.dtype).flatten(), dim=0,
                              eps=1e-6)
        heads = (weights @ torch.cat((feature, feature.new_ones(1)))).tanh()
        first, second = frame.controls.detach().to(self.device, self.weights.dtype).unbind(0)
        return first + heads[0] * (second - first) + .35 * heads[1:]

    @torch.no_grad()
    def act(self, frame: Frame, *, explore: bool) -> torch.Tensor:
        # Interventions, not action noise, are the source of corrective labels.
        return project(self._predict(frame, self.weights[TASKS.index(frame.task)])).cpu()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def observe(self, transition: Transition) -> None:
        self.observed += 1
        if not transition.coached:
            return
        frame = transition.obs
        if (not _executed_label(transition) or frame.features.shape != (2, 96)
                or frame.controls.shape != (2, 2)
                or not bool(torch.isfinite(frame.features).all() and torch.isfinite(frame.controls).all())):
            self.rejected += 1
            return
        weights = self.weights[TASKS.index(frame.task)]
        parameters = weights.detach().requires_grad_()
        estimate = self._predict(frame, parameters)
        target = transition.action.detach().to(estimate).clone()
        # Fit the motor proposal before projection so that saturation cannot
        # hide imitation errors or suppress their gradients.
        loss = F.smooth_l1_loss(estimate, target, beta=.15) + .01 * parameters.square().sum()
        grad, = torch.autograd.grad(loss, parameters)
        with torch.no_grad():
            weights.sub_(self.lr * grad)
        self.labels[frame.task] += 1

    def stats(self):
        return dict(observed=self.observed, rejected_labels=self.rejected, updates=sum(self.labels.values()),
                    labels_by_task=dict(self.labels), prior_examples_used=0,
                    trainable_parameters=self.weights.numel(), uncertainty_gate=False)

    def state_dict(self):
        return dict(version=1, lr=self.lr, weights=self.weights.detach().cpu().clone(),
                    labels=dict(self.labels), observed=self.observed, rejected=self.rejected)

    def load_state_dict(self, state):
        if (state["version"] != 1 or state["lr"] != self.lr
                or state["weights"].shape != self.weights.shape):
            raise ValueError("Incompatible corrections checkpoint")
        self.weights.copy_(state["weights"])
        self.labels = dict(state["labels"])
        self.observed, self.rejected = state["observed"], state["rejected"]


@dataclass(frozen=True)
class SettingsConfig:
    # Image-width fractions at a standstill: camera calibration starting
    # points for this simulated target, to check/freeze on Phase 3A data.
    far_span: tuple[float, float] = (.095, .150)
    near_span: tuple[float, float] = (.170, .265)
    min_votes: int = 2
    max_votes: int = 3

    def __post_init__(self):
        if not (0 < self.far_span[0] < self.far_span[1] < self.near_span[0] < self.near_span[1] <= 1
                and 1 <= self.min_votes <= self.max_votes):
            raise ValueError("Invalid physical settings calibration")


class Settings:
    """Bounded sign votes over observed stops and turns, with fixed driving skills.

    Each task has its own small persistent setting. Ambiguous episodes supply
    no vote. The default remains active until the alternative has replicated
    evidence. Only one vote per episode keeps long takeovers from dominating.
    """

    def __init__(self, device, seed, prior=(), *, config=None):
        self.config = config if config is not None else SettingsConfig()
        self.votes = dict.fromkeys(TASKS, 0)
        self.sources = dict(stop_width=0, passage_motion=0, passage_controls=0, dock_width=0)
        self.observed = self.rejected = self.abstained = 0
        self._last_task, self._last_elapsed, self._voted = None, None, False

    def act(self, frame: Frame, *, explore: bool) -> torch.Tensor:
        return frame.controls[int(self.votes[frame.task] >= self.config.min_votes)].detach().cpu().clone()

    def _stop_vote(self, row: Transition):
        widths = row.obs.red_span, row.next_obs.red_span
        if (row.obs.elapsed_s < 2 or float(row.action.abs().max()) > .025
                or not all(isfinite(w) and w > 0 for w in widths)
                or abs(widths[1] - widths[0]) > .025):
            return None
        width = sum(widths) / 2
        if self.config.far_span[0] <= width <= self.config.far_span[1]:
            return 1, f"{row.obs.task}_width"
        if self.config.near_span[0] <= width <= self.config.near_span[1]:
            return -1, f"{row.obs.task}_width"
        return None

    @staticmethod
    def _passage_vote(row: Transition):
        turn, speed = row.action.tolist()  # Positive steering is right.
        blue, next_blue = row.obs.blue_center, row.next_obs.blue_center
        if speed < .20 or abs(turn) < .17 or row.obs.elapsed_s < 1:
            return None
        if blue is not None and (not isfinite(blue) or abs(blue) > .70):
            return None
        direction = 1 if turn > 0 else -1
        # An approaching barrier shifting away from the turn supports that
        # commitment. Merely straightening beside a peripheral barrier does not.
        if blue is not None and next_blue is not None and isfinite(next_blue):
            apparent_motion = direction * (blue - next_blue)
            if -.99 <= direction * next_blue <= -.30 and apparent_motion >= .08:
                return direction, "passage_motion"
            if abs(next_blue) > 1 or apparent_motion <= -.08:
                return None

        # If motion is unavailable, use only well-separated opposing turn
        # commands. The candidate actions are public frozen-skill predictions.
        steer = row.obs.controls[:, 0]
        if steer[0] <= -.12 and steer[1] >= .12:
            cost = (steer - turn).square()
            expected = int(direction > 0)
            if cost[1 - expected] - cost[expected] >= .08:
                return direction, "passage_controls"
        return None

    def observe(self, transition: Transition) -> None:
        self.observed += 1
        task, elapsed = transition.obs.task, transition.obs.elapsed_s
        if not _executed_label(transition):
            self.rejected += int(transition.coached)
            return
        if (task != self._last_task or self._last_elapsed is None or elapsed < self._last_elapsed):
            self._voted = False
        duplicate_clock = task == self._last_task and elapsed == self._last_elapsed
        self._last_task, self._last_elapsed = task, elapsed

        if transition.coached:
            if duplicate_clock:
                self.rejected += 1
            else:
                vote = None if self._voted else (self._passage_vote(transition) if task == "passage"
                                                 else self._stop_vote(transition))
                if vote is None:
                    self.abstained += 1
                else:
                    change, source = vote
                    limit = self.config.max_votes
                    self.votes[task] = max(-limit, min(limit, self.votes[task] + change))
                    self.sources[source] += 1
                    self._voted = True

        if transition.discount == 0:
            self._last_task, self._last_elapsed, self._voted = None, None, False

    def stats(self):
        return dict(observed=self.observed, rejected_labels=self.rejected, abstained_labels=self.abstained,
                    updates=sum(self.sources.values()), votes_by_task=dict(self.votes),
                    evidence_by_source=dict(self.sources), prior_examples_used=0, trainable_parameters=0)

    def state_dict(self):
        return dict(version=1, config=asdict(self.config), votes=dict(self.votes), sources=dict(self.sources),
                    observed=self.observed, rejected=self.rejected, abstained=self.abstained,
                    last_task=self._last_task, last_elapsed=self._last_elapsed, voted=self._voted)

    def load_state_dict(self, state):
        if state["version"] != 1 or state["config"] != asdict(self.config):
            raise ValueError("Incompatible simple settings checkpoint")
        self.votes, self.sources = dict(state["votes"]), dict(state["sources"])
        self.observed, self.rejected = state["observed"], state["rejected"]
        self.abstained = state["abstained"]
        self._last_task, self._last_elapsed, self._voted = state["last_task"], state["last_elapsed"], state["voted"]
