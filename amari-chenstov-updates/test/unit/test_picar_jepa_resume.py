import numpy as np
import pytest
import torch

from numerical_experiment.picar.storage import RunStore, RunCollisionError
from numerical_experiment.picar_jepa.training import Windows, fit


def _episodes():
    rng = np.random.default_rng(3)
    return [{"rgb": rng.integers(256, size=(8, 24, 32, 3), dtype=np.uint8),
             "action": rng.random((7, 4), dtype=np.float32),
             "dt": np.ones(7, np.float32)} for _ in range(2)]


def test_windows_are_contiguous_within_episode():
    items = _episodes()
    w = Windows(items)
    assert len(w) == 10
    rgb, action, _ = w.batch([4, 5], "cpu")
    np.testing.assert_array_equal(rgb[0].numpy(), items[0]["rgb"][-4:])
    np.testing.assert_array_equal(rgb[1].numpy(), items[1]["rgb"][:4])
    np.testing.assert_array_equal(action[0].numpy(), items[0]["action"][-3:])


def test_exact_cpu_resume_across_batch_and_sketch_rng(tmp_path):
    train, dev = Windows(_episodes()), Windows(_episodes())
    kwargs = dict(width=8, conditioned=True, weight=.1, batch_size=4, steps=6,
                  init_seed=1, shuffle_seed=2, sketch_seed=3, device="cpu",
                  projections=8, group_size=2)
    conf = {"experiment": "test"}

    def no_stop():
        pass

    with RunStore(tmp_path / "reference", conf, checkpoint_policy="journal-v1") as store:
        fit(store, train, dev, **kwargs, check=no_stop)
        expected = store.load_checkpoint(trusted=True)

    class Pause(Exception):
        pass

    with RunStore(tmp_path / "resume", conf, checkpoint_policy="journal-v1") as store:
        def stop():
            if (store.root / "CURRENT.json").exists():
                raise Pause()

        with pytest.raises(Pause):
            fit(store, train, dev, **kwargs, check=stop)
        assert store.load_checkpoint(trusted=True)["step"] == 2

    with RunStore(tmp_path / "resume", conf, resume=True, checkpoint_policy="journal-v1") as store:
        fit(store, train, dev, **kwargs, check=no_stop)
        actual = store.load_checkpoint(trusted=True)
        store.complete({"passed": True})
    with pytest.raises(RunCollisionError):
        RunStore(tmp_path / "resume", conf, checkpoint_policy="journal-v1")

    assert expected["history"] == actual["history"]
    assert actual["step"] == kwargs["steps"]
    for name, param in expected["model"].items():
        torch.testing.assert_close(param, actual["model"][name], rtol=0, atol=0)
    for key in ("projection", "order", "permutation"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
