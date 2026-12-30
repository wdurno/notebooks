"""Instructed visual driving; the training interface contains no world geometry."""

from collections import deque
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.robotics.actions import Calibration
from src.robotics.protocol import Control


CHOICES = ("near", "far", "left", "right")
HISTORY = 4
CAL = Calibration()


def encode(control):
    return np.array([control.steering_rad / CAL.steering_limit_rad,
                     control.drive_mps / (CAL.forward_limit_mps if control.drive_mps >= 0
                                          else CAL.reverse_limit_mps)], dtype=np.float32)


def decode(prediction):
    proposal = np.asarray(prediction, dtype=float)
    if len(proposal) == 3 and proposal[2] >= 0:
        return Control()
    turn, speed = np.clip(proposal[:2], -1, 1)
    # Fixed camera; forbid simultaneous forward and reverse weights.
    bound = max(0., speed)
    turn = float(np.clip(turn, -bound, bound))
    return Control(steering_rad=turn * CAL.steering_limit_rad,
                   drive_mps=float(speed) * (CAL.forward_limit_mps if speed >= 0 else CAL.reverse_limit_mps))


def past_indices(end, start):
    return np.maximum(np.asarray(end)[..., None] - np.arange(HISTORY - 1, -1, -1), np.asarray(start)[..., None])


class Student(nn.Module):
    def __init__(self, *, width=128, height=96):
        super().__init__()
        pooled_h, pooled_w = ((n + 7) // 8 // 2 for n in (height, width))
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(48 * pooled_h * pooled_w, 96),
            nn.LayerNorm(96), nn.SiLU(),
        )
        self.actor = nn.Sequential(nn.Linear(HISTORY * (96 + 3) + len(CHOICES), 192),
                                   nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 96),
                                   nn.SiLU(), nn.Linear(96, 3))

    def forward(self, rgb, prior, choice):
        b, t, h, w, c = rgb.shape
        z = self.encoder(rgb.reshape(b * t, h, w, c).permute(0, 3, 1, 2).float() / 255)
        z = torch.cat([z.view(b, t, -1), prior], dim=-1)
        raw = self.actor(torch.cat([z.flatten(1), F.one_hot(choice, len(CHOICES))], dim=-1))
        return torch.cat((raw[:, :2].tanh(), raw[:, 2:]), dim=-1)


def imitation_loss(prediction, controls):
    parked = (controls[:, 1] == 0).to(controls.dtype)
    # A small number of neutral intervals carry the whole two-second dwell.
    halt = F.binary_cross_entropy_with_logits(prediction[:, 2], parked,
                                             pos_weight=prediction.new_tensor(2.))
    return F.smooth_l1_loss(prediction[:, :2], controls) + halt


def pack(trajectories):
    frames, controls, history, beginnings, choices = [], [], [], [], []
    for choice, rows in trajectories:
        first = len(frames)
        for obs, actual in rows:
            frames.append(np.frombuffer(obs.rgb, dtype=np.uint8).reshape(obs.height, obs.width, 3))
            history.append((*encode(obs.executed_controls), obs.physical_time_s / 30))
            controls.append(encode(actual))
            choices.append(CHOICES.index(choice))
            beginnings.append(first)
    if not frames:
        raise ValueError("No executed teaching controls in this shard")
    return dict(rgb=np.stack(frames), prior=np.asarray(history, dtype=np.float32),
                control=np.stack(controls), choice=np.asarray(choices, dtype=np.int64),
                first=np.asarray(beginnings, dtype=np.int64))


def tensors(arrays, chosen, device):
    idx = past_indices(chosen, arrays["first"][chosen])
    keys = ("rgb", "prior", "choice", "control")
    return tuple(torch.as_tensor(arrays[k][idx if k in ("rgb", "prior") else chosen], device=device) for k in keys)


def make_policy(model, device):
    """One transient history per rollout. Only use camera, past control and clock."""
    samples = deque(maxlen=HISTORY)
    choice_id = None
    elapsed = -math.inf

    @torch.inference_mode()
    def policy(obs, choice):
        nonlocal choice_id, elapsed
        if choice not in CHOICES:
            raise ValueError("Expected an explicit foundation skill")
        if choice_id is None:
            choice_id = CHOICES.index(choice)
        if CHOICES.index(choice) != choice_id or obs.physical_time_s <= elapsed:
            raise ValueError("Start a fresh policy history for each episode")
        elapsed = obs.physical_time_s
        frame = np.frombuffer(obs.rgb, dtype=np.uint8).reshape(obs.height, obs.width, 3)
        samples.append((frame, (*encode(obs.executed_controls), elapsed / 30)))
        items = [samples[0]] * (HISTORY - len(samples)) + list(samples)
        rgb = torch.as_tensor(np.stack([item[0] for item in items])[None], device=device)
        prior = torch.tensor([[item[1] for item in items]], device=device, dtype=torch.float32)
        return decode(model(rgb, prior, torch.tensor([choice_id], device=device))[0].cpu().numpy())

    return policy
