import copy
from dataclasses import asdict, replace
import queue
import threading
from types import SimpleNamespace

import pytest

from numerical_experiment.picar import control
from numerical_experiment.picar_action_delivery import session as runtime
from numerical_experiment.picar.runtime import ModelAccess
from numerical_experiment.picar_timely_coaching.trajectory import TimelySession
from src.robotics import CommandReceipt, Control, RobotObservation
from src.robotics.simulator import SimulatorConfig


def test_snapshot_does_not_quiesce_new_commands_while_waiting_for_inference(monkeypatch):
    value = object.__new__(runtime.DeliverySession)
    value._cycle_lock = threading.RLock()
    waiting, entered = threading.Event(), threading.Event()

    class InFlight:
        def is_set(self):
            return waiting.is_set()

        def wait(self, timeout):
            entered.set()
            return waiting.wait(timeout)

    value._job = {"done": InFlight(), "id": "first"}
    value._quiescing = False
    captures, results = [], []

    def capture(self, **kwargs):
        assert self._job["done"].is_set()
        captures.append(self._job["id"])
        return {"prediction": self._job["id"]}

    monkeypatch.setattr(TimelySession, "snapshot", capture)
    thread = threading.Thread(target=lambda: results.append(value.snapshot(timeout=2.)))
    thread.start()
    try:
        assert entered.wait(1.)
        assert not value._quiescing and captures == []
        # A control tick can consume the first action and submit its successor
        # while the checkpoint caller is waiting for a consistent boundary.
        assert value._cycle_lock.acquire(timeout=.2)
        try:
            ready = threading.Event()
            ready.set()
            value._job = {"done": ready, "id": "successor"}
        finally:
            value._cycle_lock.release()
        waiting.set()
        thread.join(1.)
        assert not thread.is_alive()
        assert captures == ["successor"]
        assert results == [{"prediction": "successor"}]
    finally:
        waiting.set()
        thread.join(2.)


class Clock:
    def __init__(self):
        self.now = 100.

    def monotonic(self):
        return self.now

    def time(self):
        return 1000. + self.now

    def advance(self, seconds):
        self.now += seconds


class OneJobQueue(queue.Queue):
    def __init__(self, stop):
        super().__init__(maxsize=1)
        self.stop = stop

    def get(self, **kwargs):
        result = super().get(**kwargs)
        self.stop.set()
        return result


def observation(clock, index=0):
    return RobotObservation(run_id="unit", session_id="session", observation_id=f"image:{index}",
        capture_time_s=float(index), wall_time_s=clock.time(), physical_time_s=float(index),
        simulator_time_s=float(index), remaining_time_s=20. - index,
        width=8, height=8, rgb=bytes(192), executed_controls=Control(),
        safety_status="fake", clock_domain="simulator_seconds")


def session(monkeypatch, *, infer=None):
    clock = Clock()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(control, "time", clock)
    calls = []
    worker = SimpleNamespace(config=SimulatorConfig(width=8, height=8))

    def command(value):
        calls.append("command")
        return CommandReceipt(value.run_id, value.session_id, value.sequence_id, value.observation_id,
                              value.issued_at_s, value.controls, True, "executing",
                              value.expires_at_s, 0.)

    worker.command = command
    encoder = SimpleNamespace(timings=[], counters={})

    def before_submit(current, value):
        calls.append("coaching_and_capture")
        clock.advance(.12)
        return value

    value = runtime.DeliverySession(worker, ModelAccess(),
        infer=infer or (lambda obs, version: Control(drive_mps=.1)),
        before_submit=before_submit, receipt_callback=lambda current: calls.append("receipt"),
        encoder=encoder, clock=clock)
    value._inference_queue = OneJobQueue(value._inference_stop)
    return value, clock, encoder, calls


def test_full_service_starts_at_control_slot_before_coaching_and_preprocessing(monkeypatch):
    value, clock, encoder, calls = session(monkeypatch)

    def infer(obs, version):
        clock.advance(.35)
        encoder.timings.append({"history_length": 4, "preprocess_seconds": .1,
                               "prefill_seconds": .2, "total_seconds": .3})
        encoder.counters["backbone_passes"] = 1
        return {"controls": Control(drive_mps=.1), "instruction_ids": ["cue:1"]}

    # Rebuild the wrapper around the supplied real callback.
    value, clock, encoder, calls = session(monkeypatch, infer=infer)
    value._begin(observation(clock), startup=True)
    job = value._job
    assert calls == ["command", "receipt", "coaching_and_capture"]
    assert job["delivery_profile"]["capture_to_submit_seconds"] == pytest.approx(.12)
    clock.advance(.02)
    value._infer_loop()
    assert job["done"].is_set()
    clock.advance(.03)
    value._quiescing = True
    value._begin(observation(clock, 1))
    telemetry = value._open["timing"]["delivery"]
    assert telemetry["full_decision_service_seconds"] == pytest.approx(.49)
    assert telemetry["capture_coaching_seconds"] == pytest.approx(.12)
    assert telemetry["inference_seconds"] == pytest.approx(.35)
    assert telemetry["queue_and_lease_wait_seconds"] == pytest.approx(.02)
    assert telemetry["encoder_preprocess_seconds"] == pytest.approx(.1)
    assert telemetry["encoder_prefill_seconds"] == pytest.approx(.2)
    assert telemetry["student_and_history_seconds"] == pytest.approx(.05)
    assert telemetry["encoder_counters"] == {"backbone_passes": 1}
    assert telemetry["encoder_phases"][0]["history_length"] == 4
    assert telemetry["acceptance_latency_seconds"] == pytest.approx(.52)
    assert telemetry["instruction_ids_seen"] == ["cue:1"]
    assert telemetry["policy_controls"] == asdict(Control(drive_mps=.1))
    assert value._open["action"] is not None and value._open["fallback_reason"] is None
    assert value._open["timing"]["full_decision_service_seconds"] == pytest.approx(.49)


def test_pending_and_expired_are_exact_reasons_for_the_same_job_without_labels(monkeypatch):
    value, clock, encoder, calls = session(monkeypatch)
    value._begin(observation(clock), startup=True)
    job = value._job
    clock.advance(1.)
    value._begin(observation(clock, 1))
    pending = copy.deepcopy(value._open["timing"]["delivery"])
    assert value._open["fallback_reason"] == "inference_pending"
    assert pending["job_status"] == "pending" and pending["job_reason"] == "inference_pending"
    assert "full_decision_service_seconds" not in pending
    assert value._open["action"] is None
    assert calls.count("coaching_and_capture") == 1
    value._infer_loop()  # Deadline passed: skip model work and discard this job.
    value._quiescing = True
    value._begin(observation(clock, 2))
    expired = value._open["timing"]["delivery"]
    assert expired["job_id"] == pending["job_id"] == job["delivery_profile"]["job_id"]
    assert expired["job_status"] == "discarded" and expired["job_reason"] == "inference_expired"
    assert value._open["action"] is value._open["model_version"] is None
    assert value._open["command"].controls.drive_mps == 0.
    assert calls.count("coaching_and_capture") == 1


@pytest.mark.parametrize("pending,quiescing", [(True, False), (False, True), (True, True)])
def test_no_new_guidance_gate_while_pending_or_quiescing(monkeypatch, pending, quiescing):
    value, clock, encoder, calls = session(monkeypatch)
    value._job = object() if pending else None
    value._quiescing = quiescing
    value._submit(observation(clock))
    assert calls == ["receipt"]
    assert value._inference_queue.empty()


def test_startup_has_no_fabricated_service_sample(monkeypatch):
    value, clock, encoder, calls = session(monkeypatch)
    value._begin(observation(clock), startup=True)
    telemetry = value._open["timing"]["delivery"]
    assert telemetry["job_status"] == "startup" and telemetry["job_reason"] == "startup"
    assert "full_decision_service_seconds" not in value._open["timing"]
    assert value._open["action"] is None


def test_prior_encoder_timings_do_not_leak_into_current_service(monkeypatch):
    value, clock, encoder, calls = session(monkeypatch)
    encoder.timings.append({"total_seconds": 50., "preprocess_seconds": 25.})
    value._begin(observation(clock), startup=True)
    value._infer_loop()
    assert value._job["delivery_profile"]["encoder_phases"] == []
    assert value._job["delivery_profile"]["encoder_total_seconds"] == 0.


def test_inflight_snapshot_refuses_partial_prediction_and_completed_profile_is_serializable(monkeypatch):
    value, clock, encoder, calls = session(monkeypatch)
    value._begin(observation(clock), startup=True)
    job = value._job
    with pytest.raises(control.ControlSessionError, match="in-flight"):
        value._save_job(job, clock.monotonic())
    value._infer_loop()
    saved = value._save_job(job, clock.monotonic())
    assert saved["delivery_profile"] == job["delivery_profile"]
    assert "requested_at" not in saved and "done" not in saved
    assert saved["completed_age_s"] == 0.


def test_legacy_prediction_cannot_be_resumed_as_repaired_runtime(monkeypatch):
    value, clock, encoder, calls = session(monkeypatch)
    with pytest.raises(ValueError, match="Fix12"):
        value.restore({"prediction": {"outcome": None}})
    seen = []
    monkeypatch.setattr(TimelySession, "restore", lambda self, state: seen.append(state))
    repaired = {"prediction": {"delivery_profile": {"capture_to_submit_seconds": .12}}}
    value.restore(repaired)
    assert seen == [repaired]


def test_original_physics_and_expiry_methods_are_inherited():
    for name in ("_control_loop", "_infer_loop", "pause", "resume", "update", "close"):
        assert getattr(runtime.DeliverySession, name) is getattr(TimelySession, name)


@pytest.mark.parametrize("reason,compute,delay,new_session", [
    ("inference_expired", 1.2, 0., False),
    ("prediction_stale", .1, 2.1, False),
    ("stale_session_prediction", .1, 0., True),
])
def test_original_late_stale_and_session_rejection_is_preserved(monkeypatch, reason, compute, delay, new_session):
    def infer(obs, version):
        clock.advance(compute)
        return Control(drive_mps=.1)

    value, clock, encoder, calls = session(monkeypatch, infer=infer)
    value._begin(observation(clock), startup=True)
    value._infer_loop()
    clock.advance(delay)
    value._quiescing = True
    next_observation = observation(clock, 1)
    if new_session:
        next_observation = replace(next_observation, session_id="other-session")
    value._begin(next_observation)
    assert value._open["fallback_reason"] == reason
    assert value._open["timing"]["delivery"]["job_reason"] == reason
    assert value._open["timing"]["delivery"]["job_status"] == "discarded"
    assert value._open["action"] is value._open["policy_observation"] is None
    assert value._open["command"].controls.drive_mps == 0.


def test_original_snapshot_prediction_key_and_clock_translation_preserve_service(monkeypatch):
    def infer(obs, version):
        clock.advance(.35)
        return Control(drive_mps=.1)

    original, clock, encoder, calls = session(monkeypatch, infer=infer)
    original._begin(observation(clock), startup=True)
    original._infer_loop()
    original.worker.snapshot = lambda: {"active": True, "backend": {"highwater": 0, "receipts": []}}
    saved = original.snapshot()
    assert "prediction" in saved and "job" not in saved
    assert "delivery_profile" in saved["prediction"]
    restored, new_clock, encoder, calls = session(monkeypatch)
    new_clock.advance(1000.)
    restored.worker.restore = lambda state: None
    restored._threads = lambda: None
    restored.restore(saved)
    restored._quiescing = True
    restored._begin(observation(new_clock, 1))
    assert restored._open["action"] is not None
    telemetry = restored._open["timing"]["delivery"]
    assert telemetry["full_decision_service_seconds"] == pytest.approx(.47)
    assert telemetry["job_id"] == saved["prediction"]["delivery_profile"]["job_id"]
