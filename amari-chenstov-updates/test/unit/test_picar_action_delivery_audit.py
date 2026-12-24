"""Tiny deterministic original-sidecar fixtures; no robotics or model imports."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from numerical_experiment.picar_action_delivery import audit
from numerical_experiment.picar_action_delivery.report import ArtifactError


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def source(root, name="trajectory-one", phase="assessment", condition="R", count=1):
    unit = root / "units" / name
    write(unit / "config.json", {"operation": "collection" if name.startswith("collection") else "trajectory",
        "settings": {"condition": condition, "phase": phase, "replica": 0}})
    manifest = write(unit / "manifest.json", {"status": "completed"})
    write(unit / "COMPLETED", {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})
    for i in range(count):
        write(unit / "coaching_media" / f"{i:03}.episode.json", payload(f"episode-{i}"))
    return unit


def payload(identity="episode-0"):
    rows = []
    for i, (fallback, drive, seconds) in enumerate((("startup", 0., 0.), (None, .2, .3),
            ("inference_pending", 0., 0.), ("inference_expired", 0., 1.1), (None, 0., .4))):
        rows.append({"id": str(i), "fallback": fallback, "elapsed": 1., "start_time": float(i),
            "end_time": float(i + 1), "action": None if fallback else [1., 2.],
            "timing": {"inference_seconds": seconds}, "reward_parts": {"task": -1.},
            "receipt": {"accepted": True, "sequence_id": i, "received_at_s": float(i)},
            "execution_segments": [{"start_time": float(i), "end_time": float(i + 1),
                "command_at_s": float(i), "executed": [0., 0., 0., drive], "source": "accepted_command"}]})
    return {"schema_version": 1, "identity": {"episode_id": identity, "checkpoint": 512, "condition": "G"},
            "episode": {"success": False, "difficulty": 0., "coaching_windows": [
                {"decision_id": "cue-window", "instructions": [{"instruction_id": "stop"}], "actions": []}]}, "rows": rows}


def store(tmp_path):
    target = tmp_path / "new"
    target.mkdir()
    return SimpleNamespace(root=target, checkpoint=lambda state: saved.append(state))


@pytest.fixture(autouse=True)
def saved_states():
    global saved
    saved = []


def test_attribution_clocks_denominators_and_unknowns_are_honest(tmp_path):
    old, teacher = tmp_path / "old", tmp_path / "teacher"
    unit = source(old)
    source(teacher, "collection-one", phase="initialization")
    write(unit / "transactions" / "ignored.episode.json", {"not": "original"})
    before = {p: p.read_bytes() for root in (old, teacher) for p in root.rglob("*") if p.is_file()}
    result = audit.run(old, store(tmp_path), lambda: None, source_root=teacher)
    assert result["denominators"]["episodes"] == 2
    assert result["denominators"]["completed_latency_samples"] == 6
    assert result["denominators"]["inference_jobs"] is None
    assert result["denominators"]["physical_seconds"] == 10.
    assert {r["phase"] for r in result["by_condition_phase"]} == {"assessment", "teacher_collection"}
    assert all(r["condition"] == "R" for r in result["by_condition_phase"])
    assert all(r["history_length"] is None for r in result["history_buckets"])
    totals = {state: sum(r["seconds"] for r in result["time_rows"] if r["state"] == state)
              for state in ("moving", "policy_stop", "runtime_stop", "startup")}
    assert totals == {"moving": 2., "policy_stop": 2., "runtime_stop": 4., "startup": 2.}
    assert result["cue_rows"][0]["accepted"] is None
    assert result["fallback_evidence"]["rows_with_actor_targets"] == 0
    assert result["fallback_evidence"]["decision_transition_reward_discount_verified"] is False
    assert saved[0]["audit"] == result
    assert {p: p.read_bytes() for p in before} == before


def test_balanced_selection_and_manifest_truncation_are_deterministic(tmp_path, monkeypatch):
    old = tmp_path / "old"
    for condition in ("R", "H2", "F-off"):
        source(old, "trajectory-" + condition, condition=condition, count=5)
    monkeypatch.setattr(audit, "MAX_PER_UNIT", 2)
    target = store(tmp_path)
    result = audit.run(old, target, lambda: None)
    assert len(result["included_episodes"]) == 6
    assert {r["condition"] for r in result["episode_rows"]} == {"R", "H2", "F-off"}
    assert result == audit.run(old, target, lambda: None)
    assert all(m["truncated"] and m["included_episodes"] == 2 for m in result["manifests"])
    assert len({m["byte_quota"] for m in result["manifests"]}) == 1


def test_execution_owner_and_expiry_dont_become_policy_stops():
    value = payload()
    value["rows"][1]["execution_segments"] = [
        {"start_time": 1., "end_time": 1.25, "command_at_s": 0., "executed": [0., 0., 0., 0.], "source": "accepted_command"},
        {"start_time": 1.25, "end_time": 2., "executed": [0., 0., 0., 0.], "source": "expiry_neutral"}]
    meta = {"config": {"operation": "trajectory", "settings": {}}, "unit": "u", "source_root": "old", "path": "p"}
    summary, _, _, times, _ = audit._reduce(value, meta)
    assert summary["longest_timing_fallback_streak"] == 2
    assert any(r["reason"] == "command_expiry" and r["seconds"] == .75 for r in times)
    assert sum(r["seconds"] for r in times if r["state"] == "startup") == 1.25


@pytest.mark.parametrize("kind", ["schema", "overlap", "nonfinite", "symlink", "marker"])
def test_corrupt_or_unsafe_evidence_fails(tmp_path, kind):
    old = tmp_path / "old"
    unit = source(old)
    path = unit / "coaching_media/000.episode.json"
    value = payload()
    if kind == "schema":
        value["schema_version"] = 2
    elif kind == "overlap":
        value["rows"][1]["execution_segments"][0]["start_time"] = .5
    if kind == "symlink":
        path.unlink()
        path.symlink_to(write(tmp_path / "elsewhere.json", value))
    elif kind == "marker":
        write(unit / "COMPLETED", {"manifest_sha256": "bad"})
    elif kind == "nonfinite":
        path.write_text('{"bad":1e999}')
    else:
        write(path, value)
    with pytest.raises(ArtifactError):
        audit.run(old, store(tmp_path), lambda: None)
    assert not saved


def test_stop_callback_prevents_receipt_or_checkpoint(tmp_path):
    old = tmp_path / "old"
    source(old)
    def stop():
        raise InterruptedError("budget stop")
    with pytest.raises(InterruptedError):
        audit.run(old, store(tmp_path), stop)
    assert not saved
