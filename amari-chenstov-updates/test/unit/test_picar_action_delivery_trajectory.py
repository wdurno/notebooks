import copy
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_action_delivery import trajectory as runtime
from numerical_experiment.picar_action_delivery.config import panel_seed
from numerical_experiment.picar_coaching.trajectory import CoachingTrajectory
from numerical_experiment.picar_stm_shape.trajectory import ShapeTrajectory
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance


def physical_row(reason=None, *, elapsed=1., job=None, service=None):
    return {"fallback": reason, "elapsed": elapsed, "end_time": elapsed,
            "action": torch.zeros(7) if reason is None else None,
            "timing": {"inference_seconds": .3 if service is not None else 0.,
                       **({"full_decision_service_seconds": service} if service is not None else {}),
                       "delivery": {"job_id": job, **({"full_decision_service_seconds": service}
                                                     if service is not None else {})}}}


def runner(monkeypatch, *, enforce=True):
    result = object.__new__(runtime.DeliveryTrajectory)
    result.replica, result.phase, result.total = 1, "assessment", 1024
    result.seed, result.condition, result.collection = 31, "G", False
    result.adherence_enabled = False
    result.enforce_readiness = enforce
    result.s = {"target": 0, "n": 0, "evaluations": [], "current": None,
                "stage": "evaluate", "episode_counter": 0, "replay": [], "ready": [],
                "retired_ids": [], "round": 0, "metrics": [], "acquired_total": 0,
                "replay_rng": torch.Generator().manual_seed(2).get_state()}
    state = {"rng": torch.Generator().manual_seed(3).get_state(), "weights": torch.ones(2),
             "optimizer": {}, "archive": {"count": 3361}, "version": 0}
    result.learner = SimpleNamespace(state_dict=lambda: state)
    result.saved, result.seen = [], []
    monkeypatch.setattr(CoachingTrajectory, "save", lambda self, *a: self.saved.append(copy.deepcopy(self.s)))

    def episode(seed, *, environment):
        if result.s["current"] is None:
            result.seen.append((seed, environment))
            result.s["current"] = {"seed": seed, "success": False, "task_return": 2.,
                "environment": environment, "evaluation": True, "rows": [], "frames": [],
                "episode_id": f"evaluation:{seed}", "complete": True}

    result.episode = episode
    result.label_episode = lambda: None
    result.finish_episode = lambda: result.s.update(current=None)
    return result


def test_subclasses_shape_and_keeps_scientific_methods():
    assert issubclass(runtime.DeliveryTrajectory, ShapeTrajectory)
    for name in ("episode", "label", "work", "simulator_config", "next_history"):
        assert getattr(runtime.DeliveryTrajectory, name) is getattr(ShapeTrajectory, name)


def test_new_paired_panels_and_eight_four_eight_counts(monkeypatch):
    run = runner(monkeypatch)
    for checkpoint, acquired, count in ((0, 0, 8), (256, 271, 4), (512, 525, 4),
                                        (768, 777, 4), (1024, 1031, 8)):
        run.s.update(target=checkpoint, n=acquired)
        run.seen.clear()
        run.evaluate()
        assert run.seen == [(panel_seed("assessment", 1, environment, i), environment)
                            for environment in ("initial_A", "final_A") for i in range(count)]
        panels = [p for p in run.s["evaluations"] if p["n"] == checkpoint]
        assert [len(p["episodes"]) for p in panels] == [count, count]
        assert all(p["acquired_count"] == acquired for p in panels)
    assert run.s["stage"] == "done"


def test_frozen_explicit_original_seeds_and_one_saved_cursor(monkeypatch):
    run = runner(monkeypatch, enforce=False)
    panels = [{"environment": "initial_A", "seeds": [20, 21]},
              {"environment": "final_A", "seeds": [30, 31]}]
    before = copy.deepcopy(run.s)
    result = run.evaluate_panels(panels)
    assert run.seen == [(20, "initial_A"), (21, "initial_A"), (30, "final_A"), (31, "final_A")]
    assert [s["delivery_evaluation"]["cursor"] for s in run.saved] == [1, 2, 3, 4, 4]
    assert run.s["delivery_evaluation"]["complete"]
    assert result["learning"] is False and result["new_training_observations"] == 0
    assert run.s["replay"] == before["replay"]
    assert torch.equal(run.s["replay_rng"], before["replay_rng"])
    run.evaluate_panels(panels)
    assert len(run.seen) == 4
    with pytest.raises(ValueError, match="differ"):
        run.evaluate_panels([{"environment": "initial_A", "seeds": [999]}])


def test_frozen_resume_reuses_inflight_episode(monkeypatch):
    run = runner(monkeypatch, enforce=False)
    panels = [{"environment": "initial_A", "seeds": [50, 51]}]
    original_episode = run.episode

    def interrupt(seed, *, environment):
        original_episode(seed, environment=environment)
        if seed == 51:
            run.save()
            raise InterruptedError("in-flight checkpoint")

    run.episode = interrupt
    with pytest.raises(InterruptedError):
        run.evaluate_panels(panels)
    saved = run.saved[-1]
    assert saved["delivery_evaluation"]["cursor"] == 1
    assert saved["current"]["seed"] == 51
    resumed = runner(monkeypatch, enforce=False)
    resumed.s = saved
    resumed.evaluate_panels(panels)
    assert resumed.seen == []
    assert [e["seed"] for e in resumed.s["evaluations"][0]["episodes"]] == [50, 51]
    assert resumed.s["delivery_evaluation"]["cursor"] == 2


def test_frozen_evaluation_detects_training_mutation(monkeypatch):
    run = runner(monkeypatch, enforce=False)
    run.label_episode = lambda: run.s["ready"].append("forbidden")
    with pytest.raises(AssertionError):
        run.evaluate_panels([{"environment": "initial_A", "seeds": [1]}])


def test_frozen_rejects_different_inflight_episode(monkeypatch):
    run = runner(monkeypatch, enforce=False)
    run.s["current"] = {"seed": 900, "environment": "final_A"}
    with pytest.raises(ValueError, match="in-flight"):
        run.evaluate_panels([{"environment": "initial_A", "seeds": [1]}])


def test_health_separates_startup_pending_expired_and_distinct_jobs():
    rows = [physical_row("startup"), physical_row("inference_pending", job="a"),
            physical_row("inference_expired", job="a", service=1.2),
            physical_row(job="b", service=.4, elapsed=.5), physical_row("backend_safety")]
    health = runtime.delivery_health(rows)
    assert health["accepted_rows"] == 1 and health["startup_rows"] == 1
    assert health["fallback_rows"] == 3 and health["nonstartup_rows"] == 4
    assert health["timing_fallback_rows"] == 2 and health["service_samples"] == 2
    assert health["reason_counts"]["inference_pending"] == 1
    assert health["reason_counts"]["inference_expired"] == 1
    assert health["accepted_seconds"] == .5 and health["fallback_seconds"] == 3.
    assert health["service_max_seconds"] == 1.2
    assert health["readiness_targets_met"] is False
    assert all(row["action"] is None for row in rows if row["fallback"] is not None)


def test_health_targets_include_actual_service_not_just_compute():
    rows = [physical_row(job=str(i), service=.7) for i in range(10)]
    assert runtime.delivery_health(rows)["readiness_targets_met"]
    for row in rows:
        row["timing"]["delivery"]["full_decision_service_seconds"] = 1.1
    assert not runtime.delivery_health(rows)["readiness_targets_met"]
    assert not runtime.delivery_health([])["readiness_targets_met"]


def current_episode(run, rows, identity="train:1"):
    run.s["current"] = {"episode_id": identity, "rows": rows, "evaluation": False}


def test_watchdog_checkpoints_before_raising_and_resume_is_idempotent(monkeypatch):
    run = runner(monkeypatch)
    rows = [physical_row("startup")] + [physical_row("inference_pending") for _ in range(3)]
    current_episode(run, rows)
    with pytest.raises(runtime.RuntimeReadinessError, match="checkpoint saved"):
        run.save()
    saved = run.saved[-1]
    assert saved["delivery_watchdog"]["trip"]["fallback_reason"] == "inference_pending"
    assert saved["delivery_watchdog"]["nonstartup_rows"] == 3
    assert len(saved["current"]["runtime_rows"]) == 4
    assert saved["current"]["runtime_rows"][0]["full_service_seconds"] is None
    resumed = runner(monkeypatch)
    resumed.s = saved
    with pytest.raises(runtime.RuntimeReadinessError):
        resumed.save()
    assert resumed.s["delivery_watchdog"]["nonstartup_rows"] == 3


def test_watchdog_rolling_two_hundred_strictly_above_five_percent(monkeypatch):
    run = runner(monkeypatch)
    rows = [physical_row("inference_expired" if i % 20 == 0 else None) for i in range(200)]
    current_episode(run, rows)
    run.save()
    assert run.s["delivery_watchdog"]["trip"] is None
    run = runner(monkeypatch)
    rows = [physical_row("inference_expired" if i % 20 == 0 else None) for i in range(199)]
    current_episode(run, rows)
    run.save()
    rows.append(physical_row("inference_pending"))
    with pytest.raises(runtime.RuntimeReadinessError, match="rolling_200"):
        run.save()
    assert run.s["delivery_watchdog"]["trip"]["window_rows"] == 200


def test_watchdog_does_not_apply_rolling_threshold_before_two_hundred(monkeypatch):
    run = runner(monkeypatch)
    current_episode(run, [physical_row("inference_expired" if i % 2 == 0 else None) for i in range(199)])
    run.save()
    assert run.s["delivery_watchdog"]["trip"] is None


def test_watchdog_separates_episode_streaks_but_retains_rolling_window(monkeypatch):
    run = runner(monkeypatch)
    current_episode(run, [physical_row("startup"), physical_row("inference_pending"),
                          physical_row("inference_expired")])
    run.save()
    current_episode(run, [physical_row("startup"), physical_row("inference_pending")], "train:2")
    run.save()
    watch = run.s["delivery_watchdog"]
    assert watch["streak"] == 1 and watch["nonstartup_rows"] == 3
    assert watch["window"] == [True, True, True] and watch["trip"] is None


@pytest.mark.parametrize("enforce,current", [(False, True), (True, False)])
def test_watchdog_only_raises_when_enforced_and_episode_active(monkeypatch, enforce, current):
    run = runner(monkeypatch, enforce=enforce)
    current_episode(run, [physical_row("inference_pending") for _ in range(3)])
    if not current:
        run._update_health()
        run.s["current"] = None
    run.save()
    assert run.saved


def test_evaluate_uses_same_runtime_guard(monkeypatch):
    run = runner(monkeypatch)
    original = run.episode

    def episode(seed, *, environment):
        original(seed, environment=environment)
        run.s["current"]["rows"] = [physical_row("inference_expired") for _ in range(3)]
        run.save()

    run.episode = episode
    with pytest.raises(runtime.RuntimeReadinessError):
        run.evaluate()
    assert run.saved[-1]["delivery_evaluation"]["cursor"] == 0
    assert run.saved[-1]["current"]["evaluation"]


def test_make_coach_wraps_new_proposer_with_original_action_guidance(monkeypatch):
    from numerical_experiment.picar_action_delivery import coaching
    run = runner(monkeypatch)
    proposer = object()
    monkeypatch.setattr(coaching, "create_coach", lambda: proposer)
    coach = run.make_coach(False)
    assert isinstance(coach, ActionGuidance) and coach.coach is proposer
    assert run.make_coach(True).settings["condition"] == "U"


@pytest.mark.parametrize("evaluation,checkpoint", [(True, 0), (True, 512), (False, 768)])
def test_finalization_uses_only_new_media_and_scoped_gallery(monkeypatch, tmp_path, evaluation, checkpoint):
    from numerical_experiment.picar_action_delivery import video
    from numerical_experiment.picar_coaching import video as old_video
    run = runner(monkeypatch, enforce=False)
    run.store = SimpleNamespace(root=tmp_path)
    window = {"start_s": 0., "decision_id": "cue:1", "enabled": True, "probability": .5,
              "instructions": [], "assessable": 0, "abstentions": 0, "closed_at_s": 1.}
    run.coach = SimpleNamespace(windows=[window])
    run.features = SimpleNamespace(clear=lambda: None)
    run.archive_diagnostics = lambda: {"count": 3361}
    run.s.update(timings={"collection": 0.}, media_counts={"initial:failure": 3}, episodes=[],
                 archive_metrics=[], coaching_metrics=[], action_metrics=[])
    episode = {"episode_id": f"unit:{evaluation}:{checkpoint}", "seed": 11, "n": checkpoint,
               "evaluation": evaluation, "difficulty": 0., "rows": [], "frames": [],
               "success": False, "compliance": {}, "task_return": 0., "guidance_return": 0.}
    run.s["current"] = episode
    calls = []
    monkeypatch.setattr(video, "save_episode", lambda *a, **kw: calls.append("save") or {"path": "new.json"})
    monkeypatch.setattr(video, "render_video", lambda *a, **kw: calls.append("render") or [{"path": "new.mp4"}])
    monkeypatch.setattr(old_video, "save_episode", lambda *a, **kw: pytest.fail("old media writer"))
    monkeypatch.setattr(old_video, "render_video", lambda *a, **kw: pytest.fail("old renderer"))
    run.finish_episode = runtime.DeliveryTrajectory.finish_episode.__get__(run)
    run.finish_episode()
    assert calls == ["save", "render"]
    scope = f"{'evaluation' if evaluation else 'training'}:{checkpoint // 256}"
    assert run.s["delivery_media_counts"][scope]["initial:failure"] == 1
    assert run.s["media_counts"] == {"initial:failure": 3}
    assert run.s["current"] is None and run.s["episode_counter"] == 1
    assert episode["runtime_rows"] == []
    saved = torch.load(episode["episode_artifact"], weights_only=False)
    assert saved["media_source"]["path"] == "new.json"
    assert run.s["archive_metrics"] == [{"n": 0, "count": 3361}]


def test_private_finalizer_does_not_mutate_legacy_globals():
    copied = runtime._finish_with_delivery_media
    original = CoachingTrajectory.finish_episode
    assert copied.__code__ is original.__code__
    assert copied.__globals__ is not original.__globals__
    assert copied.__globals__["__package__"] == "numerical_experiment.picar_action_delivery"
    assert original.__globals__["__package__"] == "numerical_experiment.picar_coaching"
    assert all(copied.__globals__[key] is value for key, value in original.__globals__.items()
               if key not in ("__package__", "__spec__"))
    assert copied.__globals__["__spec__"].parent == copied.__globals__["__package__"]
