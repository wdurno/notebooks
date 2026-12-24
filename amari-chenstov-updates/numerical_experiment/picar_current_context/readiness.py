"""The complete live-clock panel, with the explicitly approved p95 allowance."""

import copy

from numerical_experiment.picar_action_delivery.readiness import summarize as original_summary
from numerical_experiment.picar_action_delivery.trajectory import DeliveryTrajectory
from numerical_experiment.picar_action_delivery.coaching import create_coach
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance
from numerical_experiment.picar_coaching.trajectory import episode_summary
from numerical_experiment.picar_evaluation_video import assert_unchanged
from numerical_experiment.picar_head_awac.model import FrozenFeatures
from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_stm_shape.model import create_learner
from src.seeding import derive_component_seed
from .config import seed, P95_LIMIT


def summarize(episodes):
    result = original_summary(episodes)
    result.update(p95_limit_seconds=P95_LIMIT, planned_episodes=24,
                  panel_complete=len(episodes) >= 24)
    result["passed"] = bool(len(episodes) >= 24 and result["fallback_fraction"] is not None
        and result["fallback_fraction"] <= .01 and result["service_p95_seconds"] is not None
        and result["service_p95_seconds"] <= P95_LIMIT
        and result["service_p99_seconds"] < 1. and result["maximum_fallback_streak"] < 3)
    return result


def run(source, model, scorer, store, check, *, feature_identity):
    class Probe(DeliveryTrajectory):
        def make_coach(self, evaluation):
            return ActionGuidance(derive_component_seed(self.seed, f"coach:{self.s['episode_counter']}"),
                condition="G" if self.probe_guidance else "U", total=self.total,
                initialization=True, coach=create_coach())

        def finish_episode(self):
            if self.s["current"] is not None:
                self.s["current"]["difficulty"] = self.s["current"]["layout"]["curriculum"]["difficulty"]
            return super().finish_episode()

    learner = create_learner(source, "H1", Recipe(**source["recipe"]), seed("readiness"))
    runner = Probe(learner, FrozenFeatures(model, feature_identity), scorer, store, check,
        model=model, phase="development", replica=0, label="readiness", seed=seed("readiness"),
        total=1024, enforce_readiness=False, resolution=(320, 240))
    before = copy.deepcopy(learner.state_dict())
    episodes = runner.s.setdefault("readiness_episodes", [])
    for index in range(len(episodes), 24):
        runner.probe_guidance = index % 2 == 0
        environment = ("initial_A", "mid_A", "final_A")[index % 3]
        runner.episode(seed(f"readiness-layout:{index}"), environment=environment)
        runner.s["current"]["panel_index"] = index
        runner.label()
        episode = runner.s["current"]
        runner.finish_episode()
        summary = episode_summary(episode)
        episodes.append(summary)
        runner.s["episodes"].append(summary)
        runner.save()
        check()
        result = summarize(episodes)
        if result["maximum_fallback_streak"] >= 3:
            break
    assert_unchanged(before, learner.state_dict())
    result = summarize(episodes)
    return {**result, "episode_summaries": episodes, "learning": False,
            "new_training_observations": 0, "early_failure": not result["panel_complete"],
            "qualification": "Engineering panel using the newly fitted shared-context initialization"}
