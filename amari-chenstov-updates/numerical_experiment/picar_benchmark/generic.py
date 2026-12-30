"""Owner-neutral cue and reusable causal features for foundation readiness."""

from collections import deque

import numpy as np
import torch
from torch.nn import functional as F

from . import foundation as visual


CUE = "Go to the red ball."


def rgb(observation):
    return np.frombuffer(observation.rgb, dtype=np.uint8).reshape(observation.height, observation.width, 3)


def visible_barrier(observation):
    red, green, blue = rgb(observation).astype(np.int16).transpose(2, 0, 1)
    mask = (blue - red >= 25) & (2 * blue >= 3 * red) & (4 * blue >= 5 * green)
    return int(mask.sum()) >= 8


def owner_neutral_route(observation):
    return "left" if visible_barrier(observation) else "near"


def make_policy(model, device, *, route=owner_neutral_route):
    driving = visual.make_policy(model, device)
    selected = None

    def policy(observation, cue):
        nonlocal selected
        if cue != CUE:
            raise ValueError("Expected the common cue, not an owner convention")
        if selected is None:
            selected = route(observation)
        return driving(observation, selected)

    return policy


class StudentContext:
    """Freeze the visual encoder and all but the action readout for adapters.

    The returned hidden representation is the qualified student's deployed
    action features. Ephemeral frame histories are never stored as owner memory.
    """

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.frames = deque(maxlen=visual.HISTORY)
        self.encoded = deque(maxlen=visual.HISTORY)
        self.last_time = -1.

    @torch.no_grad()
    def observe(self, observation):
        if observation.physical_time_s <= self.last_time:
            raise ValueError("A context must not span an episode boundary or duplicate capture")
        self.last_time = observation.physical_time_s
        self.frames.append(observation)
        row = torch.as_tensor(rgb(observation).copy(), device=self.device)
        z = self.model.encoder(row.permute(2, 0, 1).unsqueeze(0).float() / 255)[0]
        aux = z.new_tensor([*visual.encode(observation.executed_controls), self.last_time / 30])
        self.encoded.append(torch.cat((z, aux)))

    @torch.no_grad()
    def predict(self, choice):
        if not self.encoded:
            raise ValueError("Context needs a camera observation")
        taken = [self.encoded[0]] * (visual.HISTORY - len(self.encoded)) + list(self.encoded)
        index = torch.tensor([visual.CHOICES.index(choice)], device=self.device)
        x = torch.cat((torch.cat(taken).unsqueeze(0), F.one_hot(index, len(visual.CHOICES))), dim=-1)
        hidden = self.model.actor[:-1](x)[0]
        raw = self.model.actor[-1](hidden)
        proposal = torch.cat((raw[:2].tanh(), raw[2:])).cpu().numpy()
        return hidden.detach(), visual.decode(proposal)
