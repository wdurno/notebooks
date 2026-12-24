"""Complete real-clock episodes and saved-window stress without learner updates."""

import copy
from dataclasses import replace

import numpy as np

from numerical_experiment.picar_coaching.trajectory import episode_summary
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance
from numerical_experiment.picar_evaluation_video import assert_unchanged
from src.seeding import derive_component_seed
from .config import seed


def summarize(episodes):
    rows = [r for e in episodes for r in e.get("runtime_rows", [])]
    nonstartup = [r for r in rows if r.get("fallback") != "startup"]
    fallback = [r for r in nonstartup if r.get("fallback") is not None]
    service = [r["full_service_seconds"] for r in rows
               if r.get("full_service_seconds") is not None]
    streak = longest = 0
    for episode in episodes:
        streak = 0
        for row in episode.get("runtime_rows", []):
            streak = streak+1 if row.get("fallback") in ("inference_pending", "inference_expired") else 0
            longest = max(longest, streak)
    ratio = len(fallback)/len(nonstartup) if nonstartup else None
    p95, p99 = (map(float, np.quantile(service, [.95, .99])) if service else (None, None))
    return {"episodes": len(episodes), "nonstartup_intervals": len(nonstartup),
            "nonstartup_fallback_intervals": len(fallback), "fallback_fraction": ratio,
            "service_samples": len(service), "service_p95_seconds": p95,
            "service_p99_seconds": p99, "maximum_fallback_streak": longest,
            "passed": bool(len(episodes) >= 24 and ratio is not None and ratio <= .01
                           and p95 is not None and p95 <= .8 and p99 < 1. and longest < 3)}


def run(source, model, scorer, store, check, *, feature_identity):
    from .trajectory import DeliveryTrajectory
    from .coaching import create_coach
    from numerical_experiment.picar_head_awac.model import FrozenFeatures
    from numerical_experiment.picar_head_awac.learner import Recipe
    from numerical_experiment.picar_stm_shape.model import create_learner

    class Probe(DeliveryTrajectory):
        def make_coach(self, evaluation):
            return ActionGuidance(derive_component_seed(self.seed, f"coach:{self.s['episode_counter']}"),
                condition="G" if self.probe_guidance else "U", total=self.total,
                initialization=True, coach=create_coach())

        def finish_episode(self):
            if self.s["current"] is not None:
                self.s["current"]["difficulty"] = self.s["current"]["layout"]["curriculum"]["difficulty"]
            return super().finish_episode()

    recipe = Recipe(**source["recipe"])
    # One unit owns the entire panel and its in-flight episode recovery state.
    learner = create_learner(source, "H1", recipe, seed("readiness"))
    runner = Probe(learner, FrozenFeatures(model, feature_identity), scorer, store, check,
        model=model, phase="development", replica=0, label="readiness", seed=seed("readiness"),
        total=1024, enforce_readiness=False, resolution=(320, 240))
    before = copy.deepcopy(learner.state_dict())
    runner.s.setdefault("readiness_episodes", [])
    for index in range(len(runner.s["readiness_episodes"]), 24):
        environment = ("initial_A", "mid_A", "final_A")[index % 3]
        runner.probe_guidance = index % 2 == 0
        runner.episode(seed(f"readiness-layout:{index}"), environment=environment)
        runner.s["current"]["panel_index"] = index
        runner.label()
        episode = runner.s["current"]
        runner.finish_episode()
        summary = episode_summary(episode)
        runner.s["readiness_episodes"].append(summary)
        runner.s["episodes"].append(summary)
        runner.save()
        check()
    assert_unchanged(before, learner.state_dict())
    episodes = runner.s["readiness_episodes"]
    result = summarize(episodes)
    return {**result, "episode_summaries": episodes, "learning": False,
            "new_training_observations": 0,
            "qualification": "Engineering panel, conditional on the shared initialized policy"}
