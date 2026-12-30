from pathlib import Path

import numpy as np
import pytest

from mathematical_art.campaign_state import Campaign, Pause, _atomic_write_bytes
from mathematical_art.rendering.descriptions import descriptions
from mathematical_art.scenes import technical_scene, track, validate


def campaign(tmp_path):
    return Campaign(tmp_path, "test", {"seed": 17, "active_hours": 1.0, "reserve_hours": .1})


def test_seal_and_verify(tmp_path):
    c = campaign(tmp_path)
    with c.open():
        with c.unit("runs", "partial", inputs={"upstream": "a"}) as root:
            _atomic_write_bytes(root / "output", b"science")
        closed = c.verified("runs", "partial", {"upstream": "a"})
        assert closed == c.path("runs", "partial")
        with pytest.raises(ValueError, match="Stale"):
            c.verified("runs", "partial", {"upstream": "b"})
        with pytest.raises(FileExistsError):
            with c.unit("runs", "partial", inputs={"upstream": "a"}):
                pass
        (closed / "output").write_bytes(b"changed")
        with pytest.raises(ValueError, match="corrupt"):
            c.verified("runs", "partial")


def test_resume_partial_and_stop(tmp_path):
    c = campaign(tmp_path)
    with pytest.raises(Pause), c.open():
        with c.unit("runs", "fit") as root:
            _atomic_write_bytes(root / "cursor", b"7")
            c.stop = True
            c.check()
    assert c.verified("runs", "fit") is None
    newer = campaign(tmp_path)
    with newer.open(resume=True), newer.unit("runs", "fit") as root:
        assert (root / "cursor").read_text() == "7"
    assert newer.verified("runs", "fit") is not None
    assert newer.seed("init") != newer.seed("rollout")


def test_scene_keeps_every_original_vertex():
    x = np.array([[0, 0], [1, 1], [1, 2]])

    def lift(z):
        return np.c_[z, z[:, 0]*z[:, 1]]

    t = np.array([0, .4321, 1])
    path = track(x, "test", lift=lift, times=t)
    np.testing.assert_array_equal(np.asarray(path["points"])[np.searchsorted(path["times"], t)], lift(x))
    scene = technical_scene()
    validate(scene)
    scene["tracks"][0]["times"][0] = .5
    with pytest.raises(ValueError, match="invalid sampled"):
        validate(scene)


def test_artifact_only_publication_does_not_start_a_run(tmp_path):
    c = campaign(tmp_path)
    with c.writer(), c.unit("renders", "descriptions", progress=False) as path:
        _atomic_write_bytes(path / "output", b"viewer")
    assert c.verified("renders", "descriptions") is not None
    assert not (c.root / "status.json").exists()


def test_descriptions_distinguish_simulation_and_projections():
    settings = {"probe_count": 512, "teacher_batch": 32}
    fixture = {"meta": {"sample_size": 64}}
    noise = descriptions("sde-small", fixture, settings)
    assert "m = 64" in noise[0]["text"] and "not trained policies" in noise[0]["text"]
    assert "exact conditional Fisher" in noise[1]["text"]
    assert "Crosswind" in noise[2]["text"] and "inset" not in noise[2]["text"]
    fixture["inset"] = {"label": "frozen checkpoint"}
    endpoint = descriptions("whole", fixture, settings)
    pca = descriptions("whole-global", fixture, settings)
    assert endpoint[0] == pca[0] and "PCA" not in endpoint[1]["text"]
    assert "same Fisher-derived endpoint sheet" in pca[1]["text"]
    assert "checkpoint" in pca[2]["text"]
