from types import SimpleNamespace

import torch

from numerical_experiment.picar_stm_shape.trajectory import ShapeTrajectory


def test_evaluation_panels_share_layouts_across_checkpoints_without_training():
    runner = object.__new__(ShapeTrajectory)
    runner.replica, runner.phase, runner.total = 1, "assessment", 1024
    runner.s = {"target": 0, "n": 0, "evaluations": [], "current": None}
    state = {"rng": torch.Generator().manual_seed(3).get_state(), "value": torch.ones(2)}
    runner.learner = SimpleNamespace(state_dict=lambda: state)
    seen = []

    def episode(seed, environment):
        seen.append((seed, environment))
        runner.s["current"] = {"seed": seed, "success": False, "task_return": 2.,
                               "environment": environment, "rows": [], "frames": []}

    runner.episode = episode
    runner.label_episode = lambda: None
    runner.finish_episode = lambda: runner.s.update(current=None)
    runner.save = lambda: None
    runner.evaluate()
    first = list(seen)
    assert len(first) == 16
    assert runner.s["stage"] == "collect"
    seen.clear()
    runner.s.update(target=256, n=271)
    runner.evaluate()
    assert seen == first[:4]+first[8:12]
    assert all(p["acquired_count"] == 271 for p in runner.s["evaluations"] if p["n"] == 256)
    seen.clear()
    runner.s.update(target=1024, n=1031)
    runner.evaluate()
    assert seen == first
    assert runner.s["stage"] == "done"
    assert len({s for s, _ in first}) == 16
