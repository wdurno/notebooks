import threading

import pytest

from numerical_experiment.picar_coaching.session import CoachingSession
from numerical_experiment.picar_timely_coaching.trajectory import TimelySession


@pytest.mark.parametrize("pending,quiescing", [(True, False), (False, True), (True, True)])
def test_pending_inference_records_receipt_without_a_new_gate(monkeypatch, pending, quiescing):
    session = object.__new__(TimelySession)
    session._condition = threading.Condition()
    session._job = object() if pending else None
    session._quiescing = quiescing
    seen = []
    session.receipt_callback = lambda current: seen.append("receipt")
    monkeypatch.setattr(CoachingSession, "_submit", lambda *args: pytest.fail("must not draw a new gate"))
    session._submit(object())
    assert seen == ["receipt"]


def test_one_new_job_receives_one_guidance_callback(monkeypatch):
    session = object.__new__(TimelySession)
    session._condition = threading.Condition()
    session._job, session._quiescing = None, False
    seen = []
    session.receipt_callback = lambda current: seen.append("receipt")
    monkeypatch.setattr(CoachingSession, "_submit", lambda *args: seen.append("new decision"))
    session._submit(object())
    assert seen == ["receipt", "new decision"]


def test_corrective_gallery_and_finalizer_publish_identical_sources(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from numerical_experiment.picar.storage import RunStore
    from numerical_experiment.picar_coaching import video
    from numerical_experiment.picar_coaching.trajectory import CoachingTrajectory
    from numerical_experiment.picar_timely_coaching.trajectory import TimelyTrajectory
    with RunStore(tmp_path / "unit", {}, checkpoint_policy="journal-v1") as store:
        episode = {"episode_id": "gallery", "seed": 1, "n": 0, "success": False,
                   "evaluation": False, "difficulty": .5, "rows": [], "frames": []}
        runner = object.__new__(TimelyTrajectory)
        runner.s = {"current": episode}
        runner.store, runner.condition, runner.phase = store, "G", "initialization"
        runner.coach = SimpleNamespace(windows=[{"start_s": 0., "instructions": [{"maneuver": "steer_left"}]}])
        calls = []

        def render(store, ep, **kwargs):
            kwargs.pop("selection")
            calls.append(video.save_episode(store, ep, **kwargs))
            return [{"path": "example.mp4"}]

        def finish(self):
            ep = self.s["current"]
            ep.update(difficulty_start=ep["difficulty"], difficulty_end=ep["difficulty"])
            calls.append(video.save_episode(self.store, ep, condition=self.condition,
                                            phase=self.phase, checkpoint=ep["n"]))
            self.s["current"] = None

        monkeypatch.setattr(video, "render_video", render)
        monkeypatch.setattr(CoachingTrajectory, "finish_episode", finish)
        runner.finish_episode()
        assert len(calls) == 2 and calls[0] == calls[1]
        assert episode["corrective_example"] is True
