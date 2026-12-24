import math

import numpy as np
import pytest

from numerical_experiment.picar.storage import JOURNAL_CHECKPOINT_POLICY, RunStore
from numerical_experiment.picar_creativity import VERSION
from numerical_experiment.picar_creativity.video import save_episode
from numerical_experiment.picar_jepa import data


def _saved_practice(root, *, gap=False, corrupt_media=False, corrupt_frame=False, budget=False):
    config = {"version": VERSION, "operation": "path-R", "settings": {"condition": "R"},
              "checkpoint_policy": JOURNAL_CHECKPOINT_POLICY}
    with RunStore(root, config, checkpoint_policy="journal-v1") as store:
        refs = [store.frames.put(np.full((8, 12, 3), value, dtype=np.uint8)) for value in (3, 90, 170)]
        eid = "train:42:0"
        end_reason = "budget" if budget else "deadline"
        command = {"source": "accepted_command", "executed": [.4, -.1, -.3, .2]}
        fallback = {"source": "expiry_neutral", "executed": [.4, -.1, 0., 0.]}
        rows = [
            {"elapsed": 1., "start_time": .25, "end_time": 1., "terminal": False, "truncated": False,
             "execution_segments": [{**command, "start_time": 0., "end_time": .25},
                                    {**fallback, "start_time": .3 if gap else .25, "end_time": 1.}],
             "timing": {"contact": {"unsafe_contact_s": .1}}},
            {"elapsed": .5, "start_time": 1., "end_time": 1.5, "terminal": not budget, "truncated": budget,
             "end_reason": end_reason, "timing": {"contact": {"unsafe_contact_s": 0.}},
             "execution_segments": [{**command, "executed": [0., -.1, .2, -.1],
                                     "start_time": 1., "end_time": 1.5}]},
        ]
        frames = []
        for i, row in enumerate(rows):
            row.update(id=f"{eid}:{i}", arrival=i, frame_ref=refs[i + 1], action=[999],
                       requested_controls={"drive_mps": 999})
            frames.append({"seed": 42, "run_id": "fixture", "reset_count": 1, "clock_start_ticks": 0,
                           "config": {"width": 12, "height": 8, "physics_dt_s": .25},
                           "observations": [[f"frame-{i + 1}", row["end_time"]]]})
        clip = {"seed": 42, "episode_id": eid, "initial_frame_ref": refs[0], "initial_frame_time": 0.,
                "difficulty": .5, "n": 0, "evaluation": False, "environment": None,
                "end_reason": end_reason, "rows": rows, "frames": frames}
        media = save_episode(store, clip, condition="R", phase="assessment", checkpoint=0)
        summary = {key: clip[key] for key in ("seed", "episode_id", "difficulty", "n", "evaluation", "end_reason")}
        summary.update(complete=True, phase="assessment", condition="R", interval_count=2, media_source=media,
                       budget_truncated=budget)
        store.checkpoint({"stage": "done"})
        store.complete({"operation": "path-R", "episodes": [
            summary, {"evaluation": True, "episode_id": "eval:99:1"},
            {"evaluation": False, "episode_id": "diagnostic:99:2"},
        ]})
    if corrupt_media:
        (root / media["path"]).write_bytes(b"{}")
    if corrupt_frame:
        (root / "frames" / (refs[-1][7:] + ".npy")).unlink()
    return root


def test_read_receipted_practice_without_replay_and_use_actual_segment_means(tmp_path, monkeypatch):
    unit = _saved_practice(tmp_path / "units/path-R-fixture", budget=True)
    before = {path: path.stat().st_mtime_ns for path in unit.rglob("*") if path.is_file()}

    def no_simulator(*args, **kwargs):
        pytest.fail("archive extraction must not restore or start the simulator")

    monkeypatch.setattr(data.CreativityBackend, "__init__", no_simulator)
    audit = {}
    (episode,) = data.archive_episodes(tmp_path, size=None, audit=audit)
    assert audit["usable_episodes"] == audit["episodes"] == 1
    assert audit["usable_rows"] == 2 and not audit["rejections"]
    assert episode["source"] == "archive" and episode["seed"] == 42 and not episode["terminal"]
    assert episode["metadata"]["budget_truncated"] and episode["metadata"]["layout_family"] == 42
    assert episode["rgb"].shape == (3, 8, 12, 3)
    np.testing.assert_array_equal(episode["rgb"][:, 0, 0, 0], [3, 90, 170])
    np.testing.assert_array_equal(episode["dt"], [1., .5])
    np.testing.assert_allclose(episode["action"], [[.4, -.1, -.075, .05], [0., -.1, .2, -.1]])
    np.testing.assert_array_equal(episode["contact"], [True, False])
    assert episode["metadata"]["mixed"] == episode["metadata"]["fallback"] == [True, False]
    assert np.isnan(episode["geometry"]).all() and "visible" not in episode
    assert "requested_controls" not in episode and "frames" not in episode
    resized, = data.archive_episodes(unit, size=(6, 4))
    assert resized["rgb"].shape == (3, 4, 6, 3)
    assert before == {path: path.stat().st_mtime_ns for path in unit.rglob("*") if path.is_file()}


@pytest.mark.parametrize(("damage", "reason"), [("gap", "gap"), ("corrupt_media", "checksum"),
                                                   ("corrupt_frame", "missing/corrupt frame")])
def test_bad_archived_episode_is_counted_and_never_spliced(tmp_path, damage, reason):
    unit = _saved_practice(tmp_path / "path-R-fixture", **{damage: True})
    audit = {}
    assert list(data.archive_episodes(unit, audit=audit)) == []
    assert audit["unusable_rows"] == 2 and audit["unusable_episodes"] == 1
    assert reason in audit["rejections"][0]["reason"]


def test_unsealed_summary_is_not_treated_as_an_unusable_row(tmp_path):
    unit = _saved_practice(tmp_path / "path-R-fixture")
    (unit / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="source artifact"):
        list(data.archive_episodes(unit))


def test_cpu_script_determinism_and_calibrated_turn_reverse_and_camera_alignment():
    pytest.importorskip("pybullet")
    kwargs = {"size": (32, 24), "variation": "turn_return"}
    episode = data.simulated_episode(10, .8, 20, **kwargs)
    same = data.simulated_episode(10, .8, 20, **kwargs)
    for key in ("rgb", "action", "dt", "geometry", "visible", "contact"):
        np.testing.assert_array_equal(episode[key], same[key])
    dt, action, labels = (episode[k] for k in ("dt", "action", "geometry"))
    assert episode["rgb"].shape == (len(dt) + 1, 24, 32, 3) and episode["rgb"].dtype == np.uint8
    assert episode["visible"].shape == (len(dt) + 1,) and episode["contact"].shape == dt.shape
    assert action.dtype == dt.dtype == labels.dtype == np.float32
    assert np.unique(episode["rgb"][0]).size > 4 and episode["visible"][0]
    np.testing.assert_allclose(dt, 1.)
    assert action[4, 2] * action[7, 2] < 0. and np.all(action[14:17, 3] < 0.)
    change = np.diff(np.unwrap(labels[:, 4]))
    assert abs(change[4:7].sum()) > .05 and change[4:7].sum() * change[7:10].sum() < 0.
    camera = data.simulated_episode(10, .8, 20, size=(32, 24), variation="camera")
    np.testing.assert_array_equal(camera["action"][:, 2], 0.)
    assert camera["action"][4, 0] * camera["action"][7, 0] < 0.
    assert camera["action"][4, 3] > 0. and camera["action"][10, 3] == 0.
    assert np.all(camera["action"][12:16, 3] < 0.) and camera["geometry"][16, 1] > camera["geometry"][12, 1]
    assert episode["metadata"]["layout_family"] == camera["metadata"]["layout_family"]


def test_geometry_uses_current_footprint_and_forward_probe_is_independent():
    pytest.importorskip("pybullet")
    cfg, exposure = data._sim_config(1., (32, 24))
    with data._CameraBackend(cfg, practice=True) as sim:
        sim.reset(seed=10, exposure_intervals=exposure)
        ox, oy = sim._layout["obstacle"]
        tx, ty = sim._layout["target"]
        p, cid = sim._p, sim.client_id
        for x, blocked in ((ox - .5, 1.), (ox + .5, 0.)):
            p.resetBasePositionAndOrientation(sim.vehicle_id, (x, oy, .045), (0., 0., 0., 1.), physicsClientId=cid)
            label, _ = data._labels(sim)
            assert label == pytest.approx((math.atan2(ty - oy, tx - x), math.hypot(tx - x, ty - oy),
                                           .5 - .125 - .16, blocked, 0.), abs=.004)

    args = {"size": (32, 24), "variation": "straight"}
    episode = data.simulated_episode(10, .8, 20, **args)
    assert not episode["contact"][15:18].any()  # Script backs up here; the probe drives forward instead.
    assert data.probe_contact(10, .8, 20, 15, **args) is True
    assert data.probe_contact(10, .8, 20, 0, **args) is False
    assert data.probe_contact(10, .8, 20, 20, **args) is None


def test_pack_keeps_independent_frame_and_transition_offsets(tmp_path):
    unit = _saved_practice(tmp_path / "path-R-fixture")
    e, = data.archive_episodes(unit, size=None)
    other = {**e, "rgb": e["rgb"][:2], "geometry": e["geometry"][:2], "dt": e["dt"][:1],
             "action": e["action"][:1], "contact": e["contact"][:1], "visible": np.ones(2, dtype=bool)}
    combined = data.pack(iter((e, other)))
    np.testing.assert_array_equal(combined["frame_offsets"], [0, 3, 5])
    np.testing.assert_array_equal(combined["transition_offsets"], [0, 2, 3])
    np.testing.assert_array_equal(combined["rgb"][3:], other["rgb"])
    np.testing.assert_array_equal(combined["visible_known"], [False, False, False, True, True])
    assert combined["metadata"][0]["source"] == "archive"
    with pytest.raises(ValueError, match="incompatible episode rgb"):
        data.pack((e, {**other, "rgb": other["rgb"][:, :, :-1]}))
