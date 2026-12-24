import copy
import hashlib

import pytest
import torch

from numerical_experiment.picar_alignment_coverage.data import TensorRows
from numerical_experiment.picar_current_context.data import CurrentContextRows


def saved_record(tmp_path, *, length=4):
    store = TensorRows(tmp_path, writable=True)

    def put(name, tensor):
        return store.put(hashlib.sha256(name.encode()).hexdigest(), tensor)

    record = {"grid": [1, 2], "controls": torch.zeros(1, length, 4),
              "elapsed": torch.zeros(1, length, 1), "next_controls": torch.ones(1, length, 4),
              "next_elapsed": torch.ones(1, length, 1)}
    for offset, key in ((0, "rows"), (10, "next_rows")):
        record[key] = [{"visual": put(f"{key}-visual-{j}", torch.full((2, 3), float(offset+j)).bfloat16()),
                        "context": put(f"{key}-context-{j}", torch.full((3,), float(100+offset+j)).bfloat16())}
                       for j in range(length)]
    return record


@pytest.mark.parametrize("length", [1, 2, 4])
def test_reads_all_visuals_broadcasts_only_last_context_and_preserves_source(tmp_path, length):
    record = saved_record(tmp_path, length=length)
    original = copy.deepcopy(record)
    original_bytes = {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}
    adapter = CurrentContextRows(tmp_path, capacity=2)
    assert CurrentContextRows.history is TensorRows.history
    for next_history, offset in ((False, 0), (True, 10)):
        value = adapter.semantic(record, next_history=next_history)
        assert value.shape == (1, length, 3, 3) and value.dtype == torch.bfloat16
        for j in range(length):
            torch.testing.assert_close(value[0, j, :-1], torch.full((2, 3), float(offset+j)).bfloat16())
            torch.testing.assert_close(value[0, j, -1], torch.full((3,), float(100+offset+length-1)).bfloat16())
        value.zero_()
        assert adapter.semantic(record, next_history=next_history).abs().sum() > 0
        controls = adapter.history(record, next_history=next_history)
        torch.testing.assert_close(controls["executed_actions"], record["next_controls" if next_history else "controls"])
        assert controls["visual_grid"] == [1, 2]
    for key, expected in original.items():
        if torch.is_tensor(expected):
            torch.testing.assert_close(record[key], expected, rtol=0, atol=0)
        else:
            assert record[key] == expected
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")} == original_bytes


def test_does_not_load_old_prefix_context_files(tmp_path):
    record = saved_record(tmp_path)
    for key in ("rows", "next_rows"):
        for row in record[key][:-1]:
            (tmp_path/(row["context"]["key"]+".pt")).unlink()
    adapter = CurrentContextRows(tmp_path)
    assert adapter.semantic(record).shape == (1, 4, 3, 3)
    assert adapter.semantic(record, next_history=True).shape == (1, 4, 3, 3)


@pytest.mark.parametrize("record", [None, {}, {"rows": []}, {"rows": "invalid"},
    {"rows": [{}]}, {"rows": [{"visual": {}}]},
    {"rows": [{"visual": {}, "context": {}}]},
    {"rows": [{"visual": None, "context": None}]*5}])
def test_rejects_malformed_records(tmp_path, record):
    with pytest.raises(ValueError, match="frozen"):
        CurrentContextRows(tmp_path).semantic(record)


@pytest.mark.parametrize("kind", ["visual_rank", "visual_size", "visual_width", "context_rank",
                                   "context_width", "dtype", "nonfinite"])
def test_rejects_malformed_feature_tensors(tmp_path, kind):
    record = saved_record(tmp_path)
    values = {"visual_rank": torch.zeros(3), "visual_size": torch.zeros(0, 3),
              "visual_width": torch.zeros(2, 4), "context_rank": torch.zeros(1, 3),
              "context_width": torch.zeros(4), "dtype": torch.zeros(2, 3).double(),
              "nonfinite": torch.full((2, 3), float("nan"))}
    tensor = values[kind]
    if kind != "dtype":
        tensor = tensor.bfloat16()
    store = TensorRows(tmp_path, writable=True)
    ref = store.put(hashlib.sha256(kind.encode()).hexdigest(), tensor)
    if kind.startswith("context"):
        record["rows"][-1]["context"] = ref
    else:
        record["rows"][0]["visual"] = ref
    with pytest.raises(ValueError, match="visual|context|precision|nonfinite"):
        CurrentContextRows(tmp_path).semantic(record)


def test_missing_or_corrupt_artifacts_fail_without_repair(tmp_path):
    record = saved_record(tmp_path)
    context = tmp_path/(record["rows"][-1]["context"]["key"]+".pt")
    context.write_bytes(context.read_bytes()[:-10])
    with pytest.raises(ValueError, match="checksum"):
        CurrentContextRows(tmp_path).semantic(record)
    context.unlink()
    with pytest.raises(FileNotFoundError):
        CurrentContextRows(tmp_path).semantic(record)
    assert not context.exists()
    with pytest.raises(ValueError, match="next_rows"):
        CurrentContextRows(tmp_path).semantic({"rows": record["rows"]}, next_history=True)
