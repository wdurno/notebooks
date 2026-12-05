"""Scope the numerical archive repair to the new Fix10 producer."""

from numerical_experiment.picar_head_awac.learner import Learner as OriginalLearner
from .archive import Archive


class Learner(OriginalLearner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.archive = Archive.from_state_dict(self.archive.state_dict(), device=self.device)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.archive = Archive.from_state_dict(state["archive"], device=self.device)
