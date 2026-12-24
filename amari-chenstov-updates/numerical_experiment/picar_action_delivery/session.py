"""Observe the established independent clock without relaxing its deadlines."""

import copy
import math
import threading
import time

from numerical_experiment.picar_timely_coaching.trajectory import TimelySession


class DeliverySession(TimelySession):
    """Attach capture-to-service and capture-to-acceptance telemetry to rows.

    ``clock`` controls profiling only; the inherited physical watchdog keeps
    its original monotonic clock and command-expiry contract. Encoder phases
    come from the actual encoder call, not an isolated head benchmark.
    """

    def __init__(self, *args, encoder=None, clock=None, **kwargs):
        self.encoder = encoder
        self.clock = time if clock is None else clock
        self._dispatch_job = None
        self._dispatch_started = None
        super().__init__(*args, **kwargs)
        original_infer = self.infer
        if original_infer is not None:
            def infer(observation, version):
                job = self._job
                profile = dict(job["delivery_profile"])
                timings = getattr(self.encoder, "timings", [])
                previous = timings[-1] if timings else None
                counters = dict(getattr(self.encoder, "counters", {}))
                started = self.clock.monotonic()
                try:
                    return original_infer(observation, version)
                finally:
                    elapsed = self.clock.monotonic() - started
                    timings = list(getattr(self.encoder, "timings", []))
                    if previous is not None:
                        index = next((i for i, row in enumerate(timings) if row is previous), None)
                        timings = timings[index + 1:] if index is not None else []
                    profile["inference_callback_seconds"] = elapsed
                    profile["encoder_phases"] = copy.deepcopy(timings)
                    for key in ("preprocess_seconds", "prefill_seconds", "total_seconds",
                                "lock_wait_seconds", "backbone_seconds"):
                        profile["encoder_" + key] = sum(float(row.get(key, 0.)) for row in timings)
                    profile["student_and_history_seconds"] = max(
                        0., elapsed - profile["encoder_total_seconds"])
                    profile["encoder_counters"] = {
                        key: value - counters.get(key, 0)
                        for key, value in getattr(self.encoder, "counters", {}).items()}
                    job["delivery_profile"] = profile
            self.infer = infer

    def _annotate_open(self):
        opened = self._open
        if opened is None or "delivery" in opened["timing"]:
            return
        job = self._dispatch_job
        reason = opened["fallback_reason"]
        telemetry = {"job_reason": reason, "job_status": "startup" if reason == "startup" else
                     "accepted" if opened["action"] is not None else "no_prediction",
                     "dispatch_seconds": self.clock.monotonic() - self._dispatch_started}
        if job is not None:
            # These timestamps are already translated by ControlSession.restore.
            # A completion racing the command RPC must not turn an interval
            # already selected as pending into a fictitious discard receipt.
            pending = reason == "inference_pending" and self._job is job
            done = job["done"].is_set() and not pending
            profile = copy.deepcopy(job.get("delivery_profile", {}))
            overhead = profile.get("capture_to_submit_seconds", 0.)
            age = max(0., time.monotonic() - job["requested_at"])
            telemetry.update(profile, job_id=profile.get("job_id"), job_completed=done,
                             job_age_seconds=overhead + age,
                             queue_and_lease_wait_seconds=job["lease_wait_s"],
                             inference_seconds=job["compute_s"])
            if done:
                telemetry["full_decision_service_seconds"] = (
                    overhead + job["completed_at"] - job["requested_at"])
                telemetry["job_status"] = "accepted" if opened["action"] is not None else "discarded"
                outcome = job.get("outcome") or {}
                telemetry["instruction_ids_seen"] = list(outcome.get("instruction_ids", []))
                controls = outcome.get("controls")
                if controls is not None:
                    from dataclasses import asdict
                    telemetry["policy_controls"] = asdict(controls)
            else:
                telemetry["job_status"] = "pending"
            if opened["action"] is not None:
                telemetry["acceptance_latency_seconds"] = overhead + age
            telemetry["job_reason"] = reason or job.get("fallback_reason")
        opened["timing"]["delivery"] = telemetry
        for key in ("full_decision_service_seconds", "acceptance_latency_seconds"):
            if key in telemetry:
                opened["timing"][key] = telemetry[key]

    def _begin(self, observation, *, startup=False):
        self._dispatch_job = self._job
        self._dispatch_started = self.clock.monotonic()
        super()._begin(observation, startup=startup)
        # The terminal-command race returns without invoking _submit.
        self._annotate_open()

    def _submit(self, observation):
        self._annotate_open()
        self.receipt_callback(self)
        with self._condition:
            if self._quiescing or self._job is not None:
                return
        started = self.clock.monotonic()
        capture_age = max(0., self.clock.time() - observation.wall_time_s)
        observation = self.before_submit(self, observation)
        coached = self.clock.monotonic()
        with self._condition:
            if self._quiescing or self._job is not None:
                return
            requested_at = time.monotonic()
            job = {"observation": observation, "requested_at": requested_at,
                   "deadline": self._deadline, "completed_at": None, "outcome": None,
                   "error": None, "fallback_reason": None, "done": threading.Event(),
                   "lease_wait_s": 0., "compute_s": 0.,
                   "delivery_profile": {
                       "job_id": f"{observation.session_id}:{observation.observation_id}",
                       "observation_id": observation.observation_id,
                       "capture_time_s": observation.capture_time_s,
                       "capture_to_submit_seconds": max(0., requested_at - (self._deadline - self.period_s)),
                       "capture_coaching_seconds": coached - started,
                       "prior_capture_age_seconds": capture_age}}
            self._job = job
            self._inference_queue.put_nowait(job)

    def restore(self, state):
        # Legacy snapshots are not valid repaired-runtime continuations.
        prediction = state.get("prediction")
        if prediction is not None and "delivery_profile" not in prediction:
            raise ValueError("prediction snapshot lacks Fix12 delivery instrumentation")
        return super().restore(state)

    def snapshot(self, *, timeout=10., capture_external=None):
        # Waiting while quiescing can let the control thread consume a ready
        # action and suppress its successor. Wait first, then freeze only the
        # short, completed-job capture under the same control-cycle lock.
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("snapshot timeout must be finite and positive")
        deadline = time.monotonic()+timeout
        while True:
            with self._cycle_lock:
                job = self._job
                if job is None or job["done"].is_set():
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("completed-job snapshot deadline exceeded")
                    return super().snapshot(timeout=remaining, capture_external=capture_external)
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not job["done"].wait(remaining):
                raise TimeoutError("in-flight inference prevented a consistent snapshot")
