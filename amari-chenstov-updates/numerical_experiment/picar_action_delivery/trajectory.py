"""Fix11 science with explicit Fix12 delivery telemetry and engineering stops."""

import copy
from collections import Counter
import importlib.util
from types import FunctionType

from src.seeding import derive_component_seed
from numerical_experiment.picar_coaching.trajectory import (
    CoachingTrajectory, difficulty_group, episode_summary,
)
from numerical_experiment.picar_evaluation_video import assert_unchanged
from numerical_experiment.picar_stm_shape.trajectory import ShapeTrajectory
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance
from .config import panel_seed
from .session import DeliverySession


TIMING_FALLBACKS = frozenset(("inference_pending", "inference_expired", "prediction_stale",
                             "command_expired"))


class RuntimeReadinessError(RuntimeError):
    """The saved trajectory needs engineering review, not parameter retuning."""


def _quantile(values, probability):
    if not values:
        return None
    values = sorted(values)
    at = (len(values) - 1) * probability
    lo = int(at)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (at - lo)


def delivery_health(rows):
    """Physical-interval denominators and distinct-job service distributions."""
    reasons, durations, services, accepted_latencies = Counter(), Counter(), {}, []
    accepted = startup = fallback = timing_fallback = streak = longest = 0
    for index, row in enumerate(rows):
        reason, elapsed = row.get("fallback"), float(row.get("elapsed", 0.))
        is_accepted = reason is None and row.get("action") is not None
        accepted += is_accepted
        startup += reason == "startup"
        fallback += reason is not None and reason != "startup"
        timing_fallback += reason in TIMING_FALLBACKS
        streak = streak + 1 if reason in TIMING_FALLBACKS else 0
        longest = max(longest, streak)
        reasons[reason or ("accepted" if is_accepted else "unlabelled")] += 1
        durations[reason or ("accepted" if is_accepted else "unlabelled")] += elapsed
        timing = row.get("timing", {})
        delivery = timing.get("delivery", {})
        service = delivery.get("full_decision_service_seconds", timing.get("full_decision_service_seconds"))
        if service is not None:
            services[delivery.get("job_id") or f"row:{index}"] = float(service)
        latency = delivery.get("acceptance_latency_seconds", timing.get("acceptance_latency_seconds"))
        if is_accepted and latency is not None:
            accepted_latencies.append(float(latency))
    nonstartup = len(rows) - startup
    service = list(services.values())
    return {"schema_version": 1, "rows": len(rows), "nonstartup_rows": nonstartup,
            "accepted_rows": accepted, "startup_rows": startup, "fallback_rows": fallback,
            "timing_fallback_rows": timing_fallback,
            "fallback_fraction": fallback / nonstartup if nonstartup else None,
            "timing_fallback_fraction": timing_fallback / nonstartup if nonstartup else None,
            "reason_counts": dict(reasons), "reason_seconds": dict(durations),
            "accepted_seconds": durations["accepted"], "startup_seconds": durations["startup"],
            "fallback_seconds": sum(v for k, v in durations.items() if k in reasons and
                                    k not in ("accepted", "startup", "unlabelled")),
            "longest_timing_fallback_streak": longest, "service_samples": len(service),
            "full_decision_service_seconds": service, "service_p95_seconds": _quantile(service, .95),
            "service_p99_seconds": _quantile(service, .99),
            "service_max_seconds": max(service, default=None),
            "acceptance_latency_seconds": accepted_latencies,
            "readiness_targets_met": bool(nonstartup and service and
                fallback / nonstartup <= .01 and longest < 3 and
                _quantile(service, .95) <= .8 and _quantile(service, .99) < 1.)}


# Only relative media imports change. Historical modules and their globals stay
# untouched, including the numerical/statistical finalization implementation.
_base_finish = CoachingTrajectory.finish_episode
_finish_with_delivery_media = FunctionType(
    _base_finish.__code__, {**_base_finish.__globals__, "__package__": __package__,
                           "__spec__": importlib.util.spec_from_loader(__name__, loader=None)},
    _base_finish.__name__, _base_finish.__defaults__, _base_finish.__closure__)


class DeliveryTrajectory(ShapeTrajectory):
    def __init__(self, *args, enforce_readiness=True, **kwargs):
        if type(enforce_readiness) is not bool:
            raise ValueError("enforce_readiness must be Boolean")
        self.enforce_readiness = enforce_readiness
        super().__init__(*args, **kwargs)
        self.s.setdefault("delivery_watchdog", {
            "episode_id": None, "cursor": 0, "window": [], "streak": 0,
            "longest_streak": 0, "nonstartup_rows": 0, "timing_fallback_rows": 0, "trip": None})

    def make_coach(self, evaluation):
        kwargs = {"condition": "U" if evaluation else self.condition,
                  "total": self.total, "initialization": self.collection}
        seed = derive_component_seed(self.seed, f"coach:{self.s['episode_counter']}")
        try:
            from .coaching import create_coach
        except ModuleNotFoundError as exc:
            if exc.name != __package__ + ".coaching":
                raise
            return ActionGuidance(seed, **kwargs)
        return ActionGuidance(seed, coach=create_coach(), **kwargs)

    def make_session(self, worker, access, infer, before_submit):
        def record(session):
            opened = session._open
            if opened and opened["action"] is not None:
                action = opened["action"]
                self.coach.record_action(opened["receipt"], generated_at_s=action["generated_at_s"],
                    decision_time_s=float(action["causal"]["decision_time"][0, -1]),
                    exposed_instruction_ids=action["instruction_ids"],
                    source="teacher" if self.collection else "student")
        return DeliverySession(worker, access, infer=infer, pending_capacity=512, own_worker=True,
            before_submit=before_submit, receipt_callback=record, encoder=self.model.encoder)

    def _update_health(self):
        episode = self.s.get("current")
        if episode is None:
            return
        episode["delivery_health"] = delivery_health(episode["rows"])
        episode["runtime_rows"] = [{"fallback": row.get("fallback"),
            "full_service_seconds": row.get("timing", {}).get("full_decision_service_seconds"),
            "elapsed": row.get("elapsed", 0.), "end_time": row.get("end_time"),
            "inference_seconds": row.get("timing", {}).get("inference_seconds", 0.),
            "job_id": row.get("timing", {}).get("delivery", {}).get("job_id")}
            for row in episode["rows"]]
        watch = self.s.setdefault("delivery_watchdog", {
            "episode_id": None, "cursor": 0, "window": [], "streak": 0,
            "longest_streak": 0, "nonstartup_rows": 0, "timing_fallback_rows": 0, "trip": None})
        if watch["episode_id"] != episode["episode_id"]:
            watch.update(episode_id=episode["episode_id"], cursor=0, streak=0)
        for index in range(watch["cursor"], len(episode["rows"])):
            row = episode["rows"][index]
            reason = row.get("fallback")
            watch["cursor"] = index + 1
            if reason == "startup":
                watch["streak"] = 0
                continue
            missed = reason in TIMING_FALLBACKS
            watch["nonstartup_rows"] += 1
            watch["timing_fallback_rows"] += missed
            watch["window"] = (watch["window"] + [missed])[-200:]
            watch["streak"] = watch["streak"] + 1 if missed else 0
            watch["longest_streak"] = max(watch["longest_streak"], watch["streak"])
            trigger = ("three_consecutive_timing_fallbacks" if watch["streak"] >= 3 else
                       "rolling_200_timing_fallback_fraction_above_5_percent"
                       if len(watch["window"]) == 200 and sum(watch["window"]) / 200 > .05 else None)
            if trigger and watch["trip"] is None:
                watch["trip"] = {"reason": trigger, "episode_id": episode["episode_id"],
                                 "row_index": index, "fallback_reason": reason,
                                 "consecutive": watch["streak"], "window_rows": len(watch["window"]),
                                 "window_fallbacks": sum(watch["window"])}

    def save(self, session=None, history=None):
        self._update_health()
        super().save(session, history)
        watch = self.s.get("delivery_watchdog", {})
        if self.enforce_readiness and self.s.get("current") is not None and watch.get("trip"):
            raise RuntimeReadinessError("Fix12 checkpoint saved; engineering review required: "
                                        + watch["trip"]["reason"])

    def finish_episode(self):
        episode = self.s["current"]
        if episode is None:
            return _finish_with_delivery_media(self)
        self._update_health()
        windows = self.coach.windows
        episode.update(difficulty_start=episode["difficulty"], difficulty_end=episode["difficulty"],
            guidance_status="coached" if any(w["instructions"] for w in windows) else "uncoached",
            difficulty_group=difficulty_group(episode["difficulty"]), cohort=self.phase,
            protocol={"guidance_clock": "per_action", "adherence_enabled": False, "reward_mode": "task_only"})
        for row in episode["rows"]:
            at = row.get("generated_at")
            window = next((w for w in reversed(windows) if at is not None and w["start_s"] <= at + 1e-6), None)
            if window is not None:
                row["guidance_decision"] = {"decision_id": window["decision_id"],
                    "enabled": window["enabled"], "probability": window["probability"],
                    "instruction_ids": list(row.get("instruction_ids_seen", []))}
        scope = f"{'evaluation' if episode['evaluation'] else 'training'}:{int(episode['n']) // 256}"
        directional = any("steer_" in c.get("maneuver", "") or "turn_" in c.get("maneuver", "")
                          for w in windows for c in w["instructions"])
        counts = self.s.setdefault("delivery_corrective_media_counts", {})
        if directional and not episode["evaluation"] and counts.get(scope, 0) < 3 and not episode.get("videos"):
            from .video import render_video
            episode["corrective_example"] = True
            episode["videos"] = render_video(self.store, episode, condition=self.condition,
                phase=self.phase, checkpoint=episode["n"], selection="outcome_gallery")
            counts[scope] = counts.get(scope, 0) + 1
        original_counts = self.s["media_counts"]
        self.s["media_counts"] = self.s.setdefault("delivery_media_counts", {}).setdefault(scope, {})
        try:
            return _finish_with_delivery_media(self)
        finally:
            self.s["media_counts"] = original_counts

    def evaluate(self):
        count = 8 if self.s["target"] in (0, self.total) else 4
        panels = [{"environment": environment, "seeds": [
            panel_seed(self.phase, self.replica, environment, i) for i in range(count)]}
            for environment in ("initial_A", "final_A")]
        return self._evaluate_panels(panels, frozen=False)

    def evaluate_panels(self, panels):
        """Evaluate explicit original layouts, with one durable flat cursor."""
        return self._evaluate_panels(panels, frozen=True)

    def _evaluate_panels(self, panels, *, frozen):
        panels = [{"environment": spec["environment"], "seeds": list(spec["seeds"])} for spec in panels]
        if not panels or any(not p["seeds"] for p in panels):
            raise ValueError("evaluation panels must contain explicit layout seeds")
        if len({p["environment"] for p in panels}) != len(panels):
            raise ValueError("evaluation panel environments must be unique")
        n = self.s["target"]
        spec = {"n": n, "frozen": frozen, "panels": panels}
        cursor = self.s.get("delivery_evaluation")
        if cursor is None or cursor["n"] != n:
            if cursor is not None and not cursor["complete"]:
                raise ValueError("cannot replace an incomplete evaluation")
            cursor = self.s["delivery_evaluation"] = {**spec, "cursor": 0, "complete": False}
        if any(cursor[key] != value for key, value in spec.items()):
            raise ValueError("evaluation panels differ from the saved cursor")
        before = copy.deepcopy(self.learner.state_dict())
        training_keys = ("n", "replay", "ready", "retired_ids", "replay_rng", "round", "metrics",
                         "initial_records", "acquired_total")
        training = copy.deepcopy({k: self.s[k] for k in training_keys if k in self.s})
        flat = [(p["environment"], i, seed) for p in panels for i, seed in enumerate(p["seeds"])]
        try:
            for position in range(cursor["cursor"], len(flat)):
                environment, index, seed = flat[position]
                panel = next((p for p in self.s["evaluations"]
                              if p["n"] == n and p["environment"] == environment), None)
                if panel is None:
                    panel = {"n": n, "acquired_count": self.s["n"], "environment": environment, "episodes": []}
                    self.s["evaluations"].append(panel)
                # Shared initial panels can already be present in a new runner.
                if index < len(panel["episodes"]):
                    if panel["episodes"][index]["seed"] != seed:
                        raise ValueError("saved evaluation layout differs")
                    cursor["cursor"] = position + 1
                    continue
                current = self.s.get("current")
                if current is not None and (current["seed"] != seed or current["environment"] != environment):
                    raise ValueError("in-flight episode differs from the evaluation cursor")
                self.episode(seed, environment=environment)
                self.s["current"]["panel_index"] = index
                self.label_episode()
                episode = self.s["current"]
                self.finish_episode()
                panel["episodes"].append(episode_summary(episode))
                cursor["cursor"] = position + 1
                self.save()
        finally:
            assert_unchanged(before, self.learner.state_dict())
            assert_unchanged(training, {k: self.s[k] for k in training})
        cursor["complete"] = True
        self.s["stage"] = "done" if frozen or n == self.total else "collect"
        self.save()
        return {"evaluations": self.s["evaluations"], "learning": False, "new_training_observations": 0}

    def run(self):
        result = super().run()
        return {**result, "delivery_watchdog": copy.deepcopy(self.s["delivery_watchdog"])}
