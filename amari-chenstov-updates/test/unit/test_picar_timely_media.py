import copy
import hashlib
import json
from pathlib import Path

from numerical_experiment.picar_timely_coaching import report
from numerical_experiment.picar_timely_media import missing_clips, produce, VERSION


def test_gallery_quota_is_separate_for_provenance_and_difficulty(monkeypatch):
    clips = [{"provenance": provenance, "difficulty": difficulty,
              "episode": {"episode_id": f"{provenance}-{difficulty}-{i}", "success": False, "videos": []}}
             for provenance in ("student training", "unassisted assessment")
             for difficulty in ("initial", "final") for i in range(4)]
    monkeypatch.setattr(report, "_clips", lambda snapshot: copy.deepcopy(clips))
    selected = missing_clips({})
    assert len(selected) == 12
    assert all(not c["episode"]["episode_id"].endswith("-3") for c in selected)
    clips[0]["episode"]["videos"] = [{"path": "already.mp4"}]
    assert len(missing_clips({})) == 11


def test_media_is_separate_immutable_and_reused_without_scientific_writes(tmp_path, monkeypatch):
    from numerical_experiment.picar.storage import RunStore
    from numerical_experiment.picar_coaching import video
    source = tmp_path / "units" / "collection"
    episode = {"episode_id": "original-episode", "seed": 7, "n": 0, "success": False,
               "task_return": -1., "videos": [], "media_source": {"path": "source.json", "sha256": "pinned"}}
    with RunStore(source, {}, checkpoint_policy="journal-v1") as store:
        store.checkpoint({"original": True})
        store.complete({"version": report.VERSION, "operation": "collection", "settings": {"condition": "G"},
                        "episodes": [episode]})
    def files():
        return {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                for p in source.rglob("*") if p.is_file()}
    before = files()
    monkeypatch.setattr(video, "load_saved_episode", lambda store, reference: copy.deepcopy(episode))
    calls = []

    def render(store, episode, **kwargs):
        assert store.root != source and store.frames.root == source / "frames" and store.frames.readonly
        calls.append(kwargs)
        (store.root / "clip.mp4").write_bytes(b"derived media")
        return [{"path": "clip.mp4", "sha256": hashlib.sha256(b"derived media").hexdigest()}]

    monkeypatch.setattr(video, "render_video", render)
    result = produce(tmp_path, max_seconds=10, resume=True)
    assert len(result["rendered_units"]) == 1 and len(calls) == 1
    assert (tmp_path / "reporting/media_runs").exists()
    assert all((Path(p) / "producer.py").is_file() for p in result["rendered_units"])
    assert files() == before and calls[0]["phase"] == "initialization"
    snapshot = report.load_report(tmp_path)
    assert len(snapshot["supplementary_media"]) == 1
    extra = snapshot["supplementary_media"][0]["summary"]
    assert extra["version"] == VERSION and extra["source_sha256"] == "pinned"
    clip = report._clips(snapshot)[0]
    assert clip["episode"]["derived_media"] and clip["episode"]["videos"][0]["path"].endswith("clip.mp4")
    assert "rendered from saved episode, no new trial" in report.recording_outputs(snapshot, tmp_path)[0]["data"]["text/html"]
    assert produce(tmp_path, max_seconds=10, resume=True)["selected_missing_at_start"] == 0
    assert files() == before
