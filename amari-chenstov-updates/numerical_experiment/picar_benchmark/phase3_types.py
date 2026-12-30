"""Public learner boundary for the Plan 24 screening experiment."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Frame:
    task: str
    features: torch.Tensor
    controls: torch.Tensor
    red_span: float
    blue_center: float | None
    elapsed_s: float
    dock_marker: float | None = None
    dock_ball_span: float | None = None


@dataclass(frozen=True)
class Transition:
    obs: Frame
    action: torch.Tensor
    next_obs: Frame
    reward: float
    discount: float
    coached: bool
    latent: torch.Tensor | None = None
    latent_source: str | None = None


def project(control):
    """Reachable normalized turn/drive pair; camera is kept fixed."""
    turn, speed = control.clamp(-1, 1).unbind(-1)
    reach = speed.clamp_min(0)
    return torch.stack((turn.clamp(-reach, reach), speed), dim=-1)


def pack(t):
    return dict(obs=vars(t.obs), action=t.action, next_obs=vars(t.next_obs),
                reward=t.reward, discount=t.discount, coached=t.coached, latent=t.latent,
                latent_source=t.latent_source)


def unpack(row):
    return Transition(**{**row, "obs": Frame(**row["obs"]), "next_obs": Frame(**row["next_obs"])})
