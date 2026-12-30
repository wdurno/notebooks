"""Plan 24 A: reuse the sealed H1 AWAC/TD learner and evict once into EWC."""

from collections import deque
from dataclasses import asdict, replace

import numpy as np
import torch

from src.seeding import derive_component_seed

from . import foundation as visual, incumbent


class Incumbent:
    def __init__(self, device, seed, state, *, update_every=1, lr=None):
        self.learner = incumbent.create(seed, device)
        self.learner.recipe = replace(self.learner.recipe, learning_rate=incumbent.RECIPE.learning_rate
                                      if lr is None else lr)
        streams = self.learner.state_dict()["rng"]
        self.learner.load_state_dict({**state, "recipe": asdict(self.learner.recipe), "rng": streams})
        self.seed, self.update_every = seed, update_every
        self.replay = deque()
        self.acquired = self.fits = self.fd_hits = self.ewc_hits = 0

    def act(self, frame, *, explore):
        base = visual.decode(frame.controls[0].tolist())
        residual = self.learner.choose(frame.features[0], explore=explore)
        return torch.from_numpy(visual.encode(incumbent.control_from_residual(base, residual)))

    def observe(self, item):
        if item.latent is None or item.latent.shape != (7,):
            raise ValueError("The incumbent requires the actually issued pre-map chart")
        acquired = self.acquired
        self.acquired += 1
        record = dict(feature=item.obs.features[0], action=item.latent,
                      next_feature=item.next_obs.features[0], reward=item.reward,
                      discount=item.discount, **{"return": item.reward}, arrival=acquired)
        if len(self.replay) >= self.learner.recipe.capacity:
            self.learner.retire(self.replay.popleft())
        self.replay.append(record)
        if self.acquired % self.update_every:
            return
        background = list(self.replay)[:-1]
        config = self.learner.recipe
        for repeat in range(config.rounds):
            rng = np.random.default_rng(derive_component_seed(self.seed, f"awac:{acquired}:{repeat}"))
            idx = rng.choice(len(background), min(len(background), config.batch_size - 1), replace=False)
            result = self.learner.fit([record, *(background[i] for i in idx)], self.acquired)
            self.fits += 1
            self.fd_hits += int(any(row["fd"] > 0 for row in result["inner"]))
            self.ewc_hits += int(any(row["ewc_proposal_difference"] > 0 for row in result["inner"]))

    def stats(self):
        return dict(acquired=self.acquired, fits=self.fits, retired=self.learner.retired,
                    fd_fits=self.fd_hits, ewc_fits=self.ewc_hits,
                    ltm=len(self.learner.ltm), stm=len(self.learner.stm), replay=len(self.replay))

    def state_dict(self):
        return dict(learner=self.learner.state_dict(), replay=list(self.replay), acquired=self.acquired,
                    fits=self.fits, fd_hits=self.fd_hits, ewc_hits=self.ewc_hits)

    def load_state_dict(self, state):
        self.learner.load_state_dict(state["learner"])
        self.replay = deque(state["replay"])
        for key in ("acquired", "fits", "fd_hits", "ewc_hits"):
            setattr(self, key, state[key])
        if self.acquired != len(self.replay) + self.learner.retired:
            raise ValueError("Incumbent replay/retirement accounting does not balance")
