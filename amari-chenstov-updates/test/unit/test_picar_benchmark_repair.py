from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from numerical_experiment.picar_benchmark import repair, repair_sim, storage, teacher
from src.robotics.protocol import Control


def test_braking_intervention_uses_proposed_travel_before_overshoot():
    scene = teacher.layout(2, "stop")
    measured = teacher.Measurements("stop", 5., .74, 0., .15, 0., None, None)
    assert repair_sim.correction_trigger(measured, (.9, 0., 0.), scene, "far",
                                         Control(drive_mps=.2), Control(drive_mps=.06))
    assert not repair_sim.correction_trigger(measured, (.9, 0., 0.), scene, "near",
                                             Control(drive_mps=.2), Control(drive_mps=.06))


def test_nested_budgets_do_not_use_unlabeled_student_actions(tmp_path):
    for shard in range(2):
        key = f"collect-{shard:05d}"
        with storage.unit(tmp_path, key) as pending:
            choice = np.repeat(np.arange(4), 3)
            labels = np.tile([False, True, True], 4)
            for name in repair.ARTIFACTS:
                np.save(pending / f"targeted-{name}.npy", choice)
            np.save(pending / "targeted-labeled.npy", labels)
            storage.write(pending / "summary.json", {"counts": {"targeted": dict.fromkeys(repair.CHOICES, 2)}})
    groups, weights = repair.batches(tmp_path, "targeted", 4)
    assert groups[0][1].tolist() == [1, 4, 7, 10]
    assert weights.tolist() == [1.]
    wide, weights = repair.batches(tmp_path, "targeted", 12)
    assert set(groups[0][1]).issubset(wide[0][1])
    assert sum(len(idx) for _, idx in wide) == 12
    assert all(arrays["labeled"][idx].all() for arrays, idx in wide)


def test_qualification_requires_both_average_and_individual_targets():
    assert repair_sim.qualification(dict.fromkeys(repair.CHOICES, (45, 50)))
    assert not repair_sim.qualification(dict.fromkeys(repair.CHOICES, (44, 50)))
    assert not repair_sim.qualification({**dict.fromkeys(repair.CHOICES, (50, 50)), "far": (39, 50)})
    assert not repair_sim.qualification(dict.fromkeys(repair.CHOICES, (40, 40)))


def test_extension_needs_progress_in_the_same_arm():
    def row(arm, n):
        return {"arm": arm, "counts": dict.fromkeys(repair.CHOICES, (n, 100))}
    then = [row("ordinary", 71), row("targeted", 68)]
    assert repair.extension_warranted([row("ordinary", 75), row("targeted", 60)], then)
    assert not repair.extension_warranted([row("ordinary", 72), row("targeted", 68)], then)


def test_collection_only_continues_for_underfilled_cells():
    counts = {"ordinary": Counter(dict.fromkeys(repair.CHOICES, 250)),
              "targeted": Counter(near=210, far=418, left=1639, right=1681)}
    assert repair.needed_labels(counts, 250) == {"ordinary": set(), "targeted": {"near"}}
    assert repair.needed_labels(counts, 500) == {
        "ordinary": set(repair.CHOICES), "targeted": {"near", "far"},
    }


def test_copy_matches_seal_without_changing_the_source(tmp_path):
    src, dst = tmp_path / "held", tmp_path / "resumed"
    src.mkdir()
    dst.mkdir()
    key = "collect-00000"
    with storage.unit(src, key) as pending:
        storage.write(pending / "summary.json", {"counts": {}})
        (pending / "artifact").write_bytes(b"original observations")
    receipt = src / "units" / key / "COMPLETED"
    seals = {key: storage.digest(receipt)}
    c = SimpleNamespace(root=dst, guard=lambda: None, operation_is=lambda *_: None,
                        fresh_work=0, events=storage.Events(dst / "events.jsonl"))
    for _ in range(2):
        repair.reuse_units(c, src, seals)
    assert storage.digest(receipt) == seals[key]
    assert storage.digest(dst / "units" / key / "COMPLETED") == seals[key]
    assert (dst / "events.jsonl").read_text().count("\n") == 1
    with pytest.raises(RuntimeError, match="receipt changed"):
        repair.reuse_units(c, src, {key: "wrong"})
