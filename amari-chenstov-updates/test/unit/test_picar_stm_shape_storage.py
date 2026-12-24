"""CPU-only compact checkpoints and bounded sealed Fix10v2 reuse."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from numerical_experiment.picar import storage as inherited
from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.runtime import BudgetExceeded
from numerical_experiment.picar.storage import IntegrityError, RunStore
from numerical_experiment.picar_stm_shape import reuse
from numerical_experiment.picar_stm_shape import storage as compact
from numerical_experiment.picar_stm_shape.storage import CompactStore, load_compact_state


CONFIG = {"experiment": "fix11-compact-unit", "seed": 11}


def exact(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            exact(a, b)
    else:
        assert left == right


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def new_state():
    learner = {"vector": torch.zeros(3), "moment": torch.zeros(3), "step": 0}
    history = {"rows": [np.arange(3)], "pending": ["unlabeled"]}
    return {"n": 0, "learner": learner, "history": history,
            "session": {"terminal": False, "physics": {"ticks": 0},
                        "external": {"learner": learner, "history": history, "coach": {"cue": "left"}}},
            "current": {"complete": False, "rows": []}, "replay": [], "ready": [],
            "rng": torch.Generator().manual_seed(19).get_state(),
            "evaluations": [{"environment": "initial_A", "episodes": []}],
            **{field: [] for field in compact.HISTORY_FIELDS}}


def advance(state, step):
    rng = torch.Generator().set_state(state["rng"])
    delta = torch.randn(3, generator=rng)
    state["learner"]["vector"].add_(delta)
    state["learner"]["moment"].add_(delta.square())
    state["learner"]["step"] = step
    state["rng"] = rng.get_state()
    state["n"] = step
    state["session"]["physics"]["ticks"] += 4
    state["history"]["rows"].append(np.arange(step))
    state["current"]["rows"].append({"step": step, "label": None})
    state["replay"].append({"id": str(step), "visits": step})
    state["ready"] = [str(step)]
    for field in compact.HISTORY_FIELDS:
        state[field].append({"n": step, "value": delta.clone(), "complete": True})
    # This panel is intentionally mutated without replacement or versioning.
    state["evaluations"][0]["episodes"].append({"step": step})


def test_proxy_empty_and_exact_full_state_roundtrip(tmp_path):
    with RunStore(tmp_path / "run", CONFIG) as base:
        store = CompactStore(base)
        assert compact.CompactRunStore is CompactStore
        assert store.store is base and store.root == base.root and store.frames is base.frames
        assert store._current is None and store.load_checkpoint(trusted=True) is None
        with pytest.raises(ValueError, match="trusted"):
            store.load_checkpoint()
        state = new_state()
        advance(state, 1)
        before = copy.deepcopy(state)
        store.checkpoint(state, transaction_id="one", progress={"n": 1})
        exact(state, before)
        assert store._current is base._current and store.progress() == {"n": 1}
        raw = base.load_checkpoint(trusted=True)
        assert all(field not in raw for field in compact.HISTORY_FIELDS)
        restored = store.load_checkpoint(trusted=True)
        exact(restored, before)
        exact(copy.deepcopy(restored), before)
        assert restored["session"]["external"]["learner"] is restored["learner"]
        assert restored["session"]["external"]["history"] is restored["history"]
        advance(state, 2)
        store.checkpoint(state, transaction_id="two")
        exact(store.load_checkpoint(trusted=True), state)
        assert store.verify_references() == {field: 2 for field in compact.HISTORY_FIELDS}


@pytest.mark.parametrize("policy", ["legacy", "journal-v1"])
@pytest.mark.parametrize("boundary", ["blob-write", "blob-link", "blob-fsync", "blob-cleanup", "state",
                                      "pointer-before", "pointer-after"])
def test_interrupted_resumed_trajectory_matches_plain(tmp_path, monkeypatch, policy, boundary):
    root = tmp_path / "compact"
    state = new_state()
    with RunStore(root, CONFIG, checkpoint_policy=policy) as base:
        store = CompactStore(base)
        advance(state, 1)
        store.checkpoint(state, transaction_id="event-1")
        saved = copy.deepcopy(state)
        old_pointer = (root / "CURRENT.json").read_bytes()
        advance(state, 2)
        with monkeypatch.context() as faults:
            write, link, sync, atomic = compact._write_fsynced, compact.os.link, compact._fsync_directory, inherited._atomic_bytes
            unlink = Path.unlink

            def fail_write(path, data):
                if boundary == "blob-write" and path.parent.name == "compact":
                    write(path, data[:len(data) // 2])
                    raise OSError("injected blob-write")
                return write(path, data)

            def fail_link(source, dest):
                if boundary == "blob-link":
                    raise OSError("injected blob-link")
                return link(source, dest)

            def fail_sync(path):
                if boundary == "blob-fsync" and path == root / "compact":
                    raise OSError("injected blob-fsync")
                return sync(path)

            def fail_cleanup(path, *args, **kwargs):
                if boundary == "blob-cleanup" and path.parent == root / "compact" and path.name.startswith("."):
                    raise OSError("injected blob-cleanup")
                return unlink(path, *args, **kwargs)

            def fail_state(path, data):
                if boundary == "state" and path.name == "state.pt":
                    raise OSError("injected state")
                return write(path, data)

            def fail_pointer(path, data):
                if boundary == "pointer-before" and path.name == "CURRENT.json":
                    raise OSError("injected pointer-before")
                atomic(path, data)
                if boundary == "pointer-after" and path.name == "CURRENT.json":
                    raise OSError("injected pointer-after")

            faults.setattr(compact, "_write_fsynced", fail_write)
            faults.setattr(compact.os, "link", fail_link)
            faults.setattr(compact, "_fsync_directory", fail_sync)
            faults.setattr(Path, "unlink", fail_cleanup)
            faults.setattr(inherited, "_write_fsynced", fail_state)
            faults.setattr(inherited, "_atomic_bytes", fail_pointer)
            with pytest.raises(OSError, match="injected"):
                store.checkpoint(state, transaction_id="event-2")
        if boundary != "pointer-after":
            assert (root / "CURRENT.json").read_bytes() == old_pointer
            exact(store.load_checkpoint(trusted=True), saved)
        assert base._local_guard.used_bytes == sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    with CompactStore(RunStore(root, CONFIG, resume=True, checkpoint_policy=policy)) as store:
        restored = store.load_checkpoint(trusted=True)
        for step in range(restored["n"] + 1, 6):
            advance(restored, step)
            store.checkpoint(restored, transaction_id=f"event-{step}")
        final = store.load_checkpoint(trusted=True)
        store.store.complete({"operation": "trajectory"})
    plain = new_state()
    with RunStore(tmp_path / "plain", CONFIG) as base:
        for step in range(1, 6):
            advance(plain, step)
            base.checkpoint(plain)
        exact(final, base.load_checkpoint(trusted=True))
    exact(load_compact_state(root), plain)


def test_history_serialized_once_constant_size_state_and_resume_cache(tmp_path, monkeypatch):
    root = tmp_path / "run"
    serialized = []
    save = torch.save

    def observe(value, *args, **kwargs):
        if isinstance(value, dict) and set(value) == {"version", "field", "index", "previous", "value"}:
            serialized.append((value["field"], value["index"]))
        return save(value, *args, **kwargs)

    monkeypatch.setattr(torch, "save", observe)
    state = {"metrics": [], "episodes": []}
    with CompactStore(RunStore(root, CONFIG)) as store:
        sizes = []
        for step in range(24):
            state["metrics"].append({"step": step, "large": torch.ones(8192)})
            state["episodes"].append({"complete": True, "large": torch.ones(8192)})
            store.checkpoint(state)
            sizes.append((store._current["directory"] / "state.pt").stat().st_size)
        assert len(serialized) == 48 and len(set(serialized)) == 48
        assert max(sizes) < 4096 and max(sizes) - min(sizes) < 512
        old = snapshot(root / "compact")
        hashes = []
        digest = compact._digest
        monkeypatch.setattr(compact, "_digest", lambda data: (hashes.append(len(data)), digest(data))[1])
        commit = store.checkpoint(state, transaction_id="retry")
        assert store.checkpoint(state, transaction_id="retry") == commit
        assert not hashes and len(serialized) == 48
        assert snapshot(root / "compact") == old
    with CompactStore(RunStore(root, CONFIG, resume=True)) as store:
        state = store.load_checkpoint(trusted=True)
        store.checkpoint(state)
        assert len(serialized) == 48
        state["metrics"].append({"step": 24})
        store.checkpoint(state)
        assert serialized[-1] == ("metrics", 24) and len(serialized) == 49


def test_mutable_panels_incomplete_episodes_versions_replacement_and_rollback(tmp_path):
    with CompactStore(RunStore(tmp_path / "run", CONFIG)) as store:
        pending = {"complete": False, "scores": []}
        state = {"episodes": [{"complete": True, "scores": [1]}, pending],
                 "metrics": [{"loss": 1.}], "evaluations": [{"episodes": []}], "current": pending}
        store.checkpoint(state)
        initial = copy.deepcopy(state)
        raw = store.store.load_checkpoint(trusted=True)
        assert raw[compact.COMPACT_KEY]["histories"]["episodes"]["count"] == 1
        pending["scores"].append(3)
        state["evaluations"][0]["episodes"].append({"scores": [2]})
        store.checkpoint(state)
        restored = store.load_checkpoint(trusted=True)
        exact(restored, state)
        assert restored["episodes"][-1] is restored["current"]
        pending["complete"] = True
        state["current"] = None
        store.checkpoint(state)
        assert store.verify_references()["episodes"] == 2
        state["episodes"][0]["scores"].append(4)
        state["episodes"][0]["_compact_version"] = 1
        state["metrics"][0] = {"loss": 2.}
        store.checkpoint(state)
        exact(store.load_checkpoint(trusted=True), state)
        store.checkpoint(copy.deepcopy(state))
        exact(store.load_checkpoint(trusted=True), state)
        store.checkpoint(initial)
        exact(store.load_checkpoint(trusted=True), initial)
        before = snapshot(store.root / "compact")
        store.checkpoint(initial)
        assert snapshot(store.root / "compact") == before


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("tamper", ["same-size", "missing", "symlink"])
def test_blob_corruption_rejected_before_blob_unpickling(tmp_path, monkeypatch, complete, tamper):
    root = tmp_path / "run"
    with CompactStore(RunStore(root, CONFIG)) as store:
        store.checkpoint({"metrics": [{"loss": 2.}]})
        if complete:
            store.store.complete()
        path = next((root / "compact").glob("*.pt"))
        if tamper == "same-size":
            data = path.read_bytes()
            path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        elif tamper == "missing":
            path.unlink()
        else:
            other = tmp_path / "other.pt"
            path.rename(other)
            path.symlink_to(other)
        calls = []
        load = torch.load

        def observe(*args, **kwargs):
            calls.append(1)
            return load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", observe)
        with pytest.raises(IntegrityError):
            store.load_checkpoint(trusted=True)
        assert len(calls) == 1  # Only the already verified main state was loaded.
        with pytest.raises(IntegrityError):
            store.verify_references()


def test_latest_sealed_audit_without_journal_replay_and_ordinary_baseline(tmp_path, monkeypatch):
    root = tmp_path / "compact"
    with CompactStore(RunStore(root, CONFIG, checkpoint_policy="journal-v1")) as store:
        state = {"metrics": [], "evaluations": [{"episodes": []}]}
        for step in range(4):
            state["metrics"].append({"loss": step})
            store.checkpoint(state)
        store.store.complete({"operation": "trajectory"})
    baseline = tmp_path / "baseline"
    with RunStore(baseline, CONFIG) as store:
        store.checkpoint({"evaluations": [{"episodes": [{"return": 1.}]}]})
        store.complete({"operation": "baseline"})
    before = snapshot(root)
    monkeypatch.setattr(RunStore, "__init__", lambda *a, **kw: pytest.fail("opened RunStore/journal"))
    exact(load_compact_state(root), state)
    assert load_compact_state(baseline) == {"evaluations": [{"episodes": [{"return": 1.}]}]}
    assert snapshot(root) == before


@pytest.mark.parametrize("boundary", ["summary.json", "manifest.json", "COMPLETED", "after-COMPLETED"])
def test_completion_interruption_and_immutability(tmp_path, monkeypatch, boundary):
    root = tmp_path / "run"
    with CompactStore(RunStore(root, CONFIG)) as store:
        state = {"metrics": [{"loss": 1.}]}
        store.checkpoint(state)
        with pytest.raises(IntegrityError):
            load_compact_state(root)
        with monkeypatch.context() as faults:
            atomic = inherited._atomic_bytes

            def fail(path, data):
                if path.name == boundary:
                    raise OSError("completion interrupted")
                atomic(path, data)
                if boundary == "after-COMPLETED" and path.name == "COMPLETED":
                    raise OSError("completion interrupted after marker")

            faults.setattr(inherited, "_atomic_bytes", fail)
            with pytest.raises(OSError, match="interrupted"):
                store.store.complete()
    with CompactStore(RunStore(root, CONFIG, resume=True)) as store:
        exact(store.load_checkpoint(trusted=True), state)
        if not store.completed:
            store.store.complete()
        sealed = snapshot(root)
        with pytest.raises(RuntimeError, match="immutable"):
            store.checkpoint({"metrics": [{"loss": 3.}]})
        assert snapshot(root) == sealed
        exact(load_compact_state(root), state)


def test_bounds_schema_and_quota_are_enforced_before_publication(tmp_path, monkeypatch):
    with CompactStore(RunStore(tmp_path / "run", CONFIG)) as store:
        store.checkpoint({"metrics": []})
        old = (store.root / "CURRENT.json").read_bytes()
        with monkeypatch.context() as limits:
            limits.setattr(compact, "MAX_BLOB_BYTES", 32)
            with pytest.raises(ValueError, match="write bound"):
                store.checkpoint({"metrics": [{"large": torch.ones(100)}]})
        quota = store._local_guard.quota_bytes
        store._local_guard.quota_bytes = store._local_guard.used_bytes + 10
        with pytest.raises(BudgetExceeded):
            store.checkpoint({"metrics": [{"large": torch.ones(100)}]})
        store._local_guard.quota_bytes = quota
        assert (store.root / "CURRENT.json").read_bytes() == old
        state = store.store.load_checkpoint(trusted=True)
        state[compact.COMPACT_KEY]["version"] += 1
        with pytest.raises(IntegrityError, match="schema"):
            compact.inflate_refs(state, store.root)
        with pytest.raises(ValueError, match="inflated"):
            store.checkpoint(state)
        with pytest.raises(ValueError, match="list"):
            store.checkpoint({"metrics": {}})


def make_source(root, *, train_count=reuse.SOURCE_TRAIN_COUNT, model_path=None):
    train = [{"id": str(i), "feature": torch.tensor([float(i)])} for i in range(train_count)]
    states = {"selection": {"parameters": {"actor": torch.tensor([1.])},
                            "selected": {"scale": 4, "epoch": 65}},
              "initial_fit": {"selected_heads": {"critic": torch.tensor([2.])}},
              "initial_archive": {"cursor": train_count, "learner": {
                  "recipe": {"rank": 64, "pi": .025}, "vector": torch.ones(2),
                  "target": torch.ones(2), "moment": torch.zeros(2),
                  "archive": {"count": train_count}, "rng": torch.Generator().manual_seed(17).get_state()}},
              "features": {"train": train, "validation": [{"id": "not-training"}]}}
    for operation, name in reuse.SOURCE_UNITS.items():
        config = {"version": reuse.SOURCE_VERSION, "operation": operation,
                  "model_path": model_path, "protocol": {"context_length": 4}}
        with RunStore(root / "units" / name, config, checkpoint_policy="journal-v1") as store:
            store.checkpoint(states[operation])
            store.complete({"operation": operation, "version": reuse.SOURCE_VERSION})
    (root / "orchestration").mkdir()
    (root / "orchestration/config.json").write_text(canonical_json({"model_path": model_path}))
    return states


def test_load_source_only_four_latest_snapshots_no_journal_and_no_writes(tmp_path, monkeypatch):
    root = tmp_path / "source"
    states = make_source(root, model_path="cache/models/pinned-revision")
    # Irrelevant incomplete units must neither be enumerated nor validated.
    (root / "units/unrelated").mkdir()
    before = snapshot(root)
    monkeypatch.setattr(RunStore, "__init__", lambda *a, **kw: pytest.fail("opened source RunStore"))
    monkeypatch.setattr(Path, "glob", lambda *a, **kw: pytest.fail("enumerated source campaign"))
    loads = []
    load = torch.load

    def observe(*args, **kwargs):
        loads.append(kwargs)
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", observe)
    source = reuse.load_source(root)
    assert len(loads) == 4 and all(row == {"map_location": "cpu", "weights_only": True} for row in loads)
    exact(source["parameters"], states["selection"]["parameters"])
    exact(source["heads"], states["initial_fit"]["selected_heads"])
    exact(source["learner"], states["initial_archive"]["learner"])
    exact(source["train"], states["features"]["train"])
    assert source["recipe"] == source["learner"]["recipe"]
    assert source["provenance"]["train_records"] == 3361
    assert set(source["receipts"]) == set(source["summaries"]) == set(reuse.SOURCE_UNITS)
    assert source["receipts"]["selection"]["manifest_sha256"]
    assert source["model_path"] == "cache/models/pinned-revision"
    assert snapshot(root) == before
    monkeypatch.undo()
    assert reuse.load_source(root, model_path="offline/override")["model_path"] == "offline/override"
    (root / "orchestration/config.json").unlink()
    assert reuse.load_source(root)["model_path"] is None


@pytest.mark.parametrize("target", ["payload", "CURRENT.json", "manifest.json", "summary.json",
                                    "config.json", "COMPLETED", "transaction", "incomplete"])
def test_source_tampering_rejected_before_unpickling(tmp_path, monkeypatch, target):
    root = tmp_path / "source"
    make_source(root)
    unit = root / "units" / reuse.SOURCE_UNITS["selection"]
    pointer = json.loads((unit / "CURRENT.json").read_text())
    directory = unit / "transactions" / pointer["commit_id"]
    path = {"payload": directory / "state.pt", "transaction": directory / "manifest.json",
            "incomplete": unit / "COMPLETED"}.get(target, unit / target)
    if target == "incomplete":
        path.unlink()
    else:
        path.write_bytes(b"corrupt")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unpickled unverified source"))
    with pytest.raises(IntegrityError):
        reuse.load_source(root)


def test_source_read_bound_wrong_training_count_and_unpinned_model_config(tmp_path, monkeypatch):
    root = tmp_path / "source"
    make_source(root)
    with monkeypatch.context() as limits:
        limits.setattr(reuse, "MAX_STATE_BYTES", 1)
        limits.setattr(torch, "load", lambda *a, **kw: pytest.fail("read oversized source"))
        with pytest.raises(IntegrityError, match="read bound"):
            reuse.load_source(root)
    (root / "orchestration/config.json").write_text(canonical_json({"model_path": "changed"}))
    with pytest.raises(IntegrityError, match="model path"):
        reuse.load_source(root)
    other = tmp_path / "wrong-count"
    make_source(other, train_count=3)
    with pytest.raises(IntegrityError, match="3361"):
        reuse.load_source(other)
