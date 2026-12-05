"""Keep Fix9 geometry, clocks and action semantics with new component seeds."""

from numerical_experiment.picar_spatial_student.trajectory import SpatialTrajectory
from numerical_experiment.picar_coaching.trajectory import episode_summary
from .config import seed
import hashlib


class CoverageTrajectory(SpatialTrajectory):
    def __init__(self, *args, training_minimum=0, **kwargs):
        self.training_minimum = training_minimum
        super().__init__(*args, **kwargs)

    def collection_complete(self):
        records = self.s["initial_records"]
        training = sum(int.from_bytes(hashlib.sha256(
            f"{seed('split')}:fix10/{r['episode_id']}".encode()).digest()[:8], "big") % 5 != 0
            for r in records)
        return len(records) >= self.total and training >= self.training_minimum

    def evaluate(self):
        n = self.s["target"]
        count = 8 if n in (0, self.total) else 4
        for environment in ("initial_A", "final_A"):
            panel = next((p for p in self.s["evaluations"] if p["n"] == n and p["environment"] == environment), None)
            if panel is None:
                panel = {"n": n, "acquired_count": self.s["n"], "environment": environment, "episodes": []}
                self.s["evaluations"].append(panel)
            for i in range(len(panel["episodes"]), count):
                self.episode(seed(f"fresh-panel:{environment}:{i}"), environment=environment)
                self.s["current"]["panel_index"] = i
                self.label()
                episode = self.s["current"]
                self.finish_episode()
                panel["episodes"].append(episode_summary(episode))
                self.save()
        self.s["stage"] = "done" if n == self.total else "collect"
        self.save()
