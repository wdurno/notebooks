import torch
import pytest

from numerical_experiment.picar_alignment_coverage.data import nested, split_new, TensorRows


def test_nested_subsets_keep_original_and_whole_episode_order():
    original = [{"id": f"fix9/{i}", "episode_id": f"old:{i//3}", "validation": False} for i in range(807)]
    new = [{"id": f"fix10/{i}", "episode_id": f"new:{i//10}", "validation": False} for i in range(2440)]
    valid = [{"id": "val", "episode_id": "validation", "validation": True}]
    all_rows = original+new+valid
    a, b, c = [nested(all_rows, scale) for scale in (1, 2, 4)]
    assert len(a) == 808
    assert len(b) == 807+810+1
    assert {r["id"] for r in a} < {r["id"] for r in b} < {r["id"] for r in c}
    assert [r for r in a if r["validation"]] == [r for r in c if r["validation"]]
    assert len([r for r in c if not r["validation"]]) >= 3228
    with pytest.raises(ValueError, match="leakage"):
        nested(original+[{"id": "bad", "episode_id": "old:0", "validation": True}], 1)


def test_new_episode_split_is_outcome_independent():
    rows = [{"id": str(i), "episode_id": f"episode:{i//3}", "success": bool(i%2)} for i in range(90)]
    split = split_new(rows)
    flipped = split_new([{**r, "success": not r["success"]} for r in rows])
    assert [r["validation"] for r in split] == [r["validation"] for r in flipped]
    for i in range(0, 90, 3):
        assert len({r["validation"] for r in split[i:i+3]}) == 1
    assert any(r["validation"] for r in split)
    assert not all(r["validation"] for r in split)


def test_tensor_store_deduplicates_and_rejects_corruption(tmp_path):
    store = TensorRows(tmp_path, writable=True, capacity=1)
    key = "a"*64
    ref = store.put(key, torch.randn(6, 12).bfloat16())
    original = (tmp_path/(key+".pt")).read_bytes()
    assert store.put(key, torch.randn(6, 12))["sha256"] == ref["sha256"]
    assert torch.isfinite(store.get(ref)).all()
    (tmp_path/(key+".pt")).write_bytes(original[:-10])
    with pytest.raises(ValueError, match="checksum"):
        TensorRows(tmp_path).get(ref)
