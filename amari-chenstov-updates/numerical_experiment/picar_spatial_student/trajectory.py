"""Fix 8 action/guidance semantics with Fix 9 geometry and paired panels."""

import copy

from numerical_experiment.picar_timely_coaching.trajectory import TimelyTrajectory
from numerical_experiment.picar_coaching.trajectory import episode_summary
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from numerical_experiment.picar.fix2_data import history_batch
from .config import seed


class SpatialTrajectory(TimelyTrajectory):
    def __init__(self, *args, resolution=(320, 240), **kwargs):
        self.resolution = tuple(resolution)
        super().__init__(*args, **kwargs)
        if self.collection:
            self.teacher.max_pixels = self.resolution[0]*self.resolution[1]
            self.teacher.provenance["max_pixels"] = self.teacher.max_pixels

    def simulator_config(self, environment):
        from .geometry import simulator
        return simulator(self.s["n"], self.total, fixed="initial_A" if self.collection else environment,
                         width=self.resolution[0], height=self.resolution[1])

    def next_history(self, history, post):
        rows = [{"rgb": history["images"][0, j].mul(255).round().byte().permute(1, 2, 0).numpy(),
                 "time": float(history["decision_time"][0, j]),
                 "elapsed": float(history["elapsed"][0, j, 0]),
                 "action": history["executed_actions"][0, j].tolist()}
                for j in range(history["images"].shape[1])]
        rows = [r for r in rows if r["time"] < post["time"]] + [post]
        return history_batch(rows, contexts=history["contexts"][0], statuses=history.get("status_events", [[]])[0],
            deadline=float(history["episode_deadline"][0]), length=4,
            width=self.resolution[0], height=self.resolution[1])

    def collection_complete(self):
        return len(self.s["initial_records"]) >= self.total

    def archive_diagnostics(self):
        from numerical_experiment.picar_head_rank.numerics import block_diagnostics, _actor_rows
        return block_diagnostics(self.learner.archive, _actor_rows(self.learner))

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


def evaluate(model, learner, scorer, store, check, *, panels, resolution):
    runner = SpatialTrajectory(learner, FrozenFeatures(model, "fix9-development"), scorer, store, check,
        model=model, condition="G", phase="development", seed=seed("development"), total=1,
        resolution=resolution)
    before = copy.deepcopy(learner.state_dict())
    for spec in panels:
        panel = next((p for p in runner.s["evaluations"] if p["environment"] == spec["environment"]), None)
        if panel is None:
            panel = {"n": 0, "environment": spec["environment"], "episodes": []}
            runner.s["evaluations"].append(panel)
        for layout in spec["seeds"][len(panel["episodes"]):]:
            runner.episode(layout, environment=spec["environment"])
            runner.s["current"]["panel_index"] = len(panel["episodes"])
            runner.label()
            episode = runner.s["current"]
            runner.finish_episode()
            panel["episodes"].append(episode_summary(episode))
            runner.save()
    from numerical_experiment.picar_evaluation_video import assert_unchanged
    assert_unchanged(before, learner.state_dict())
    runner.s["stage"] = "done"
    runner.save()
    return {"evaluations": runner.s["evaluations"], "learning": False, "new_training_observations": 0}
