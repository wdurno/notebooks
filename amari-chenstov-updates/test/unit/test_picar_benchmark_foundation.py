import json

import numpy as np
import pytest
import torch

from numerical_experiment.picar_benchmark import foundation, storage
from src.robotics.protocol import Control, RobotObservation


def observation(t, pixels=0):
    return RobotObservation("run", "session", f"frame{t}", t, t, t, t, 30-t, 64, 48,
                            bytes([pixels]) * (64 * 48 * 3), Control(), "normal", "simulator_seconds")


def test_history_never_crosses_reset_and_student_computes_gradients():
    torch.set_num_threads(2)
    arrays = foundation.pack([("near", [(observation(0, 3), Control()),
                                       (observation(1, 4), Control(drive_mps=.1))]),
                              ("right", [(observation(0, 9), Control(steering_rad=.1))])])
    rgb, past, choice, command = foundation.tensors(arrays, np.array([1, 2]), "cpu")
    assert rgb[:, :, 0, 0, 0].tolist() == [[3, 3, 3, 4], [9, 9, 9, 9]]
    assert past[1].count_nonzero() == 0
    assert choice.tolist() == [0, 3]
    student = foundation.Student(width=64, height=48)
    foundation.imitation_loss(student(rgb, past, choice), command).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())
    policy = foundation.make_policy(student.eval(), "cpu")
    action = policy(observation(0), "near")
    foundation.CAL.validate(action)
    with pytest.raises(ValueError, match="fresh"):
        policy(observation(0), "near")


def test_decoded_controls_are_constrained_to_shared_action_set():
    assert foundation.decode([1., 1., .1]) == Control()
    for turn in (-1., 1.):
        for speed in (-1., -.5, 0., .5, 1.):
            u = foundation.decode([turn, speed])
            s, d = foundation.encode(u)
            assert abs(float(s)) <= max(0., d) + 1e-7
            assert d == pytest.approx(speed)
            assert u.pan_rad == 0


def test_interrupted_unit_is_not_visible_and_seal_is_immutable(tmp_path):
    with pytest.raises(InterruptedError), storage.unit(tmp_path, "u") as pending:
        storage.write(pending / "summary.json", {"test": 1})
        raise InterruptedError
    assert storage.sealed(tmp_path, "u") is None
    with storage.unit(tmp_path, "u") as pending:
        storage.write(pending / "summary.json", {"test": 2})
        (pending / "frames").write_bytes(b"data")
    assert storage.sealed(tmp_path, "u", verify=True)["test"] == 2
    with pytest.raises(RuntimeError, match="overwrite"), storage.unit(tmp_path, "u"):
        pass
    (tmp_path / "units/u/frames").write_bytes(b"junk")
    with pytest.raises(RuntimeError, match="checksum"):
        storage.sealed(tmp_path, "u", verify=True)


def test_torn_event_and_duplicate_are_recoverable(tmp_path):
    path = tmp_path / "events.jsonl"
    log = storage.Events(path)
    log.emit("first", "test", "0", message="ok")
    with path.open("ab") as stream:
        stream.write(b'{"id": "torn"')
    log = storage.Events(path)
    log.emit("first", "test", "0", message="ok")
    log.emit("second", "test", "0")
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == ["first", "second"]
    with storage.locked(tmp_path):
        with pytest.raises(RuntimeError, match="writer"), storage.locked(tmp_path):
            pass
