"""Causal overlays and thread-local reuse of the historical CPU renderer."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from numerical_experiment.picar_action_delivery import video
from numerical_experiment.picar_coaching import video as legacy


@pytest.fixture
def episode():
    return {"episode_id": "fix12:seed-7:ep-2", "seed": 7, "success": False,
        "protocol": {"guidance_clock": "per_action", "reward_mode": "task_only", "adherence_enabled": False},
        "frames": [{"time": t} for t in (1., 1.5)],
        "rows": [{"id": f"row-{i}", "frame_ref": f"camera-{i}", "start_time": t-.5, "end_time": t,
            "action": None, "fallback": "inference_pending", "requested_controls": {"drive_mps": 0.},
            "executed_controls": {"drive_mps": 0.}, "receipt": {"accepted": True, "sequence_id": i,
                "received_at_s": t-.5, "safety_status": "executing", "executed_controls": {"drive_mps": 0.}},
            "prediction": {"job_id": "job-8", "capture_time_s": .7, "status": "pending",
                           "instruction_ids_seen": ["cue-unused"]}, "instruction_ids_seen": []}
            for i, t in enumerate((1., 1.5))],
        "coaching_timeline": [{"kind": "instruction", "event_id": "cue-unused", "text": "Steer left.",
                               "available_at": .8}]}


def overlay(episode, row=None, at=1.):
    return video._overlay_lines(episode, episode["rows"][0] if row is None else row, at,
                               condition="O", phase="development", checkpoint=512, selection="preselected")


def test_issued_but_unused_instruction_does_not_become_runtime_guidance(episode):
    lines = overlay(episode)
    assert "Coach instruction: Steer left." in lines
    assert any("cue-unused" in line and "no accepted policy command" in line for line in lines)
    assert any("Policy command: pending" in line and "age=0.3" in line for line in lines)
    assert any("Executed control / runtime status:" in line and "reason=inference_pending" in line for line in lines)
    assert not any("Exact delivered guidance" in line or "Startup / fallback action" in line for line in lines)
    assert episode["rows"][0]["instruction_ids_seen"] == []


def test_future_and_expired_advice_never_displayed_as_current(episode):
    assert "Coach instruction: No current guidance" in overlay(episode, at=.5)
    assert not any("Steer left" in line for line in overlay(episode, at=.5))
    episode["coaching_timeline"].append({"kind": "interrupted", "target_id": "cue-unused",
        "event_id": "cue-unused:expired", "available_at": 1.2, "text": "Guidance expired: Steer left."})
    assert "Coach instruction: Steer left." in overlay(episode, at=1.)
    lines = overlay(episode, episode["rows"][1], 1.5)
    assert "Coach instruction: No current guidance" in lines
    assert "Last issued coach text (not current): Steer left." in lines
    assert any("status=expired" in line for line in lines)


def test_receipts_and_instruction_ids_are_causally_matched_not_future(episode):
    row = episode["rows"][1]
    row.update(action=[0.]*4, fallback=None, generated_at=.9,
               instruction_ids_seen=["cue-unused"], requested_controls={"drive_mps": .2})
    row["receipt"].update(received_at_s=1.3)
    assert any("no accepted policy command" in line for line in overlay(episode, at=1.))
    lines = overlay(episode, row, 1.5)
    assert any("seen by accepted command IDs=[1]" in line for line in lines)
    row["generated_at"] = .6  # Same ID cannot validate seeing a future cue.
    assert any("no accepted policy command" in line for line in overlay(episode, row, 1.5))


def test_discarded_prediction_and_backend_expiry_keep_exact_reasons(episode):
    row = episode["rows"][0]
    row.update(fallback="inference_expired", prediction={"status": "discarded", "capture_time_s": .5,
        "controls": {"drive_mps": .2}, "discard_reason": "deadline_missed", "job_id": "late-2"})
    row["execution_segments"] = [{"start_time": .5, "end_time": 1., "source": "expiry_neutral",
                                 "executed": [0., 0., 0., 0.]}]
    lines = overlay(episode)
    assert any("Policy command: discarded" in line and "0.2" in line and "age=0.5" in line for line in lines)
    assert any("Executed control / runtime status:" in line and "reason=expiry_neutral" in line for line in lines)
    assert "Prediction discard reason: deadline_missed" in lines


def test_future_prediction_result_is_pending_not_retrospectively_accepted(episode):
    row = episode["rows"][0]
    row["prediction"].update(status="accepted", finished_at_s=2., controls={"drive_mps": .2})
    lines = overlay(episode)
    assert any("Policy command: pending" in line and "controls=unavailable" in line for line in lines)


def test_legacy_fallback_has_no_invented_policy_control_or_delivered_cue(episode):
    episode["coaching_timeline"] = []
    episode["rows"][0].pop("prediction")
    lines = overlay(episode)
    assert "Coach instruction: No current guidance" in lines
    assert any("Policy command: pending | controls=unavailable | age=unavailable" in line for line in lines)


def test_parent_delivery_telemetry_is_preserved_and_displayed(episode):
    row = episode["rows"][0]
    row.pop("prediction")
    row.update(fallback="inference_expired", timing={"delivery": {
        "job_id": "delayed-job-5", "job_status": "discarded", "job_age_seconds": 1.05,
        "capture_time_s": .5, "policy_controls": {"drive_mps": .2},
        "instruction_ids_seen": ["cue-unused"], "job_reason": "inference_expired"}})
    lines = overlay(episode)
    assert any("Policy command: discarded" in line and "job=delayed-job-5" in line and "0.2" in line
               for line in lines)
    assert "Decision service age at dispatch (wall clock): 1.05s" in lines
    assert "Prediction discard reason: inference_expired" in lines
    assert any("no accepted policy command" in line for line in lines)


def test_window_expiry_does_not_extend_advice_or_backdate_final_status(episode):
    episode["coaching_windows"] = [{"scheduled_end_s": 1.25, "closed_at_s": None,
        "instructions": [{"instruction_id": "cue-unused", "status": "expired", "ended_at_s": 1.25}]}]
    assert "Coach instruction: Steer left." in overlay(episode)
    assert "Coach instruction: No current guidance" in overlay(episode, at=1.5)


class Frames:
    def get(self, reference):
        rgb = np.zeros((24, 40, 3), dtype=np.uint8)
        rgb[:] = (230, 30, 20)
        return rgb


class Renderer:
    def __init__(self, snapshot):
        self.episode_time_s = 0.

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def restore(self, snapshot):
        self.episode_time_s = snapshot["time"]

    def render_topdown(self):
        return np.full((24, 40, 3), (20, 220, 30), dtype=np.uint8)


@pytest.fixture
def store(tmp_path):
    return SimpleNamespace(root=tmp_path, completed=False, frames=Frames())


def render(store, episode):
    return video.render_video(store, episode, condition="O", phase="audit", checkpoint=0,
                              fps=2., panel_size=(160, 120))[0]


def test_save_preserves_original_hashes_and_runtime_without_mutating_input(store, episode):
    original = deepcopy(episode)
    source = video.save_episode(store, episode, condition="R", phase="frozen", checkpoint=0)
    payload = json.loads((store.root/source["path"]).read_bytes())
    assert payload["frames"] == episode["frames"]
    assert payload["provenance"]["camera_frame_refs"] == [r["frame_ref"] for r in episode["rows"]]
    assert payload["provenance"]["state_sha256"] == [hashlib.sha256(legacy._bytes(s)).hexdigest() for s in episode["frames"]]
    assert payload["rows"][0]["prediction"] == episode["rows"][0]["prediction"]
    assert episode == original
    assert video.load_saved_episode(store, source)["rows"] == payload["rows"]
    assert not list(store.root.rglob("*.mp4"))


def test_new_renderer_uses_scoped_overlay_without_modifying_legacy(store, episode, monkeypatch):
    import imageio.v2 as imageio

    subtitle, identity, old_file = legacy.subtitle_lines, legacy._identity, legacy.__file__
    captured = []
    original = video._overlay_lines

    def capture(*args, **kwargs):
        lines = original(*args, **kwargs)
        captured.extend(lines)
        return lines

    monkeypatch.setattr(video, "_overlay_lines", capture)
    monkeypatch.setattr(video, "_renderer_factory", Renderer)
    saved = render(store, episode)
    assert "Coach instruction: Steer left." in captured
    assert any("Policy command: pending" in line for line in captured)
    assert legacy.subtitle_lines is subtitle and legacy._identity is identity and legacy.__file__ == old_file
    assert saved["version"] == video.VERSION
    with imageio.get_reader(store.root/saved["path"]) as reader:
        frame = reader.get_data(0)
    assert frame[60, 80, 0] > 180 and frame[60, 240, 1] > 160
    monkeypatch.setattr(video, "_renderer_factory", lambda _: pytest.fail("resume must not rerender"))
    assert render(store, episode)["sha256"] == saved["sha256"]


def test_concurrent_adapters_never_patch_legacy_globals(tmp_path, episode, monkeypatch):
    subtitle = legacy.subtitle_lines
    monkeypatch.setattr(video, "_renderer_factory", Renderer)
    stores = [SimpleNamespace(root=tmp_path/str(i), completed=False, frames=Frames()) for i in range(2)]
    for store in stores:
        store.root.mkdir()
    with ThreadPoolExecutor(2) as pool:
        receipts = list(pool.map(lambda store: render(store, episode), stores))
    assert all(r["version"] == video.VERSION for r in receipts)
    assert legacy.subtitle_lines is subtitle


def test_sealed_media_and_changed_sources_are_refused(store, episode):
    source = video.save_episode(store, episode, condition="R", phase="frozen", checkpoint=0)
    episode["rows"][0]["prediction"]["status"] = "discarded"
    with pytest.raises(ValueError, match="differs"):
        video.save_episode(store, episode, condition="R", phase="frozen", checkpoint=0)
    (store.root/"COMPLETED").touch()
    with pytest.raises(RuntimeError, match="immutable"):
        render(store, episode)
    assert (store.root/source["path"]).is_file()


def test_derived_historical_video_writes_only_to_new_unit_and_keeps_original_sha(tmp_path, episode, monkeypatch):
    original_root, derived_root = tmp_path/"sealed-old", tmp_path/"new-derived"
    original_root.mkdir()
    derived_root.mkdir()
    original = SimpleNamespace(root=original_root, completed=False, frames=Frames())
    source = legacy.save_episode(original, episode, condition="G", phase="development", checkpoint=512)
    before = {str(path.relative_to(original_root)): path.read_bytes() for path in original_root.rglob("*")
              if path.is_file()}
    original.completed = True
    (original_root/"COMPLETED").touch()
    destination = SimpleNamespace(root=derived_root, completed=False,
        frames=SimpleNamespace(get=lambda _: pytest.fail("must read source cameras")))
    monkeypatch.setattr(video, "_renderer_factory", Renderer)
    value = video.render_saved_video(destination, original, source, condition="O", phase="audit", checkpoint=512,
                                     fps=2., panel_size=(160, 120))[0]
    payload = json.loads((derived_root/value["source"]["path"]).read_bytes())
    assert payload["provenance"]["original_source"]["descriptor"]["sha256"] == source["sha256"]
    assert payload["frames"] == episode["frames"]
    assert all((original_root/name).read_bytes() == data for name, data in before.items())
    assert not list(original_root.rglob("*.mp4"))
    assert (derived_root/value["path"]).is_file()


def test_original_unit_is_never_used_as_derived_destination(store, episode):
    source = legacy.save_episode(store, episode, condition="G", phase="development", checkpoint=512)
    with pytest.raises(ValueError, match="different new unit"):
        video.render_saved_video(store, store, source, condition="G", phase="development", checkpoint=512)
