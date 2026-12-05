"""Per-action coach injection into the established FD+TD acquisition path."""

import copy

from src.seeding import derive_component_seed
from numerical_experiment.picar_coaching.trajectory import CoachingTrajectory, episode_summary
from numerical_experiment.picar_coaching.session import CoachingSession
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from numerical_experiment.picar_initialization_repair.execution import BALANCED_PROMPT
from .config import seed
from .guidance import ActionGuidance
from .teacher import SchemaTeacher


PROMPT = BALANCED_PROMPT + """
Each current correction says what to do for ONE next action only. Follow its
immediate steering instruction even when its route description mentions the
other side. A new action can require straightening or the opposite correction.
Expired or superseded corrections describe history; they are not current orders.
"""


class TimelySession(CoachingSession):
    def __init__(self, *args, receipt_callback, **kwargs):
        super().__init__(*args, **kwargs)
        self.receipt_callback = receipt_callback

    def _submit(self, observation):
        # Receipt tracking continues during inference waits/snapshot quiescence,
        # but only a genuinely new inference job gets a new advice gate.
        self.receipt_callback(self)
        with self._condition:
            if self._quiescing or self._job is not None:
                return
        return super()._submit(observation)


class TimelyTrajectory(CoachingTrajectory):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.collection:
            self.teacher = SchemaTeacher(getattr(self.model.encoder, "teacher_encoder", self.model.encoder), PROMPT)

    def make_coach(self, evaluation):
        return ActionGuidance(derive_component_seed(self.seed, f"coach:{self.s['episode_counter']}"),
            condition="U" if evaluation else self.condition, total=self.total,
            initialization=self.collection)

    def make_session(self, worker, access, infer, before_submit):
        def record(session):
            opened = session._open
            if opened and opened["action"] is not None:
                action = opened["action"]
                self.coach.record_action(opened["receipt"], generated_at_s=action["generated_at_s"],
                    decision_time_s=float(action["causal"]["decision_time"][0, -1]),
                    exposed_instruction_ids=action["instruction_ids"],
                    source="teacher" if self.collection else "student")
        return TimelySession(worker, access, infer=infer, pending_capacity=512,
            own_worker=True, before_submit=before_submit, receipt_callback=record)

    def finish_episode(self):
        ep = self.s["current"]
        if ep is not None:
            # Both early corrective-video selection and the legacy finalizer
            # publish this same source identity. Set its final fields first.
            ep.update(difficulty_start=ep["difficulty"], difficulty_end=ep["difficulty"])
            ep["protocol"] = {"guidance_clock": "per_action", "adherence_enabled": False,
                              "reward_mode": "task_only"}
            windows = self.coach.windows
            for row in ep["rows"]:
                at = row.get("generated_at")
                w = next((w for w in reversed(windows) if at is not None
                          and w["start_s"] <= at + 1e-6), None)
                if w is not None:
                    row["guidance_decision"] = {"decision_id": w["decision_id"],
                        "enabled": w["enabled"], "probability": w["probability"],
                        "instruction_ids": list(row.get("instruction_ids_seen", []))}
            # Ensure the first few actual steering episodes are not displaced
            # by the ordinary outcome gallery's straight-driving examples.
            directional = any(c.get("maneuver") and ("steer_" in c["maneuver"] or "turn_" in c["maneuver"])
                              for w in windows for c in w["instructions"])
            count = self.s.setdefault("corrective_media_count", 0)
            if directional and not ep["evaluation"] and count < 3 and not ep.get("videos"):
                from numerical_experiment.picar_coaching.video import render_video
                ep["videos"] = render_video(self.store, ep, condition=self.condition, phase=self.phase,
                    checkpoint=ep["n"], selection="outcome_gallery")
                ep["corrective_example"] = True
                self.s["corrective_media_count"] += 1
        return super().finish_episode()

    def evaluate(self):
        n = self.s["target"]
        count = 8 if n == self.total else 4
        for environment in ("initial_A", "moderate_A"):
            panel = next((p for p in self.s["evaluations"] if p["n"] == n and p["environment"] == environment), None)
            if panel is None:
                panel = {"n": n, "acquired_count": self.s["n"], "environment": environment, "episodes": []}
                self.s["evaluations"].append(panel)
            for i in range(len(panel["episodes"]), count):
                self.episode(seed(f"fresh-panel:{environment}:{i}"), environment=environment)
                self.s["current"]["panel_index"] = i
                self.label()
                ep = self.s["current"]
                self.finish_episode()
                panel["episodes"].append(episode_summary(ep))
                self.save()
        self.s["stage"] = "done" if n == self.total else "collect"
        self.save()


def evaluate(model, learner, scorer, store, check, *, panels):
    features = FrozenFeatures(model, "fix8-development")
    runner = TimelyTrajectory(learner, features, scorer, store, check, model=model,
        condition="G", phase="development", seed=seed("development"), total=1, adherence_enabled=False)
    before = copy.deepcopy(learner.state_dict())
    for spec in panels:
        panel = next((p for p in runner.s["evaluations"] if p["environment"] == spec["environment"]), None)
        if panel is None:
            panel = {"n": 0, "environment": spec["environment"], "episodes": []}
            runner.s["evaluations"].append(panel)
        for layout in spec["seeds"][len(panel["episodes"]):]:
            runner.episode(layout, environment=spec["environment"])
            runner.s["current"]["panel_index"] = len(panel["episodes"])
            runner.label()
            ep = runner.s["current"]
            runner.finish_episode()
            panel["episodes"].append(episode_summary(ep))
            runner.save()
    from numerical_experiment.picar_evaluation_video import assert_unchanged
    assert_unchanged(before, learner.state_dict())
    runner.s["stage"] = "done"
    runner.save()
    return {"evaluations": runner.s["evaluations"], "learning": False, "new_training_observations": 0}
