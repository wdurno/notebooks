"""One physical path, with independent acquisition, fitting and test clocks."""

import copy
from dataclasses import replace
from importlib.util import spec_from_loader
from types import FunctionType

import torch

from numerical_experiment.picar_action_delivery.coaching import create_coach
from numerical_experiment.picar_action_delivery.trajectory import DeliveryTrajectory
from numerical_experiment.picar_coaching.trajectory import CoachingTrajectory, episode_summary
from numerical_experiment.picar_timely_coaching.guidance import ActionGuidance
from src.seeding import derive_component_seed

from .config import CHECKPOINTS, schedule, seed


def bind(method, **names):
    replacement = FunctionType(method.__code__, {**method.__globals__, **names},
                               method.__name__, method.__defaults__, method.__closure__)
    replacement.__kwdefaults__ = method.__kwdefaults__
    return replacement


def guidance_probability(n, _total, *, condition, initialization):
    return schedule(n)["coaching_probability"] if condition == "G" else 0.


def prefix_return(rewards, discounts, terminals):
    # Only the descriptive observed sum ends here. decision_returns still
    # receives the real mask, so the last TD label bootstraps at its next state.
    last = terminals.clone()
    last[-1] = True
    from src.continual.picar_math import discounted_returns
    return discounted_returns(rewards, discounts, last)


_label_budget_prefix = bind(CoachingTrajectory.label, discounted_returns=prefix_return)


class Guidance(ActionGuidance):
    _advance = bind(ActionGuidance.advance, guidance_probability=guidance_probability)

    def advance(self, now, acquired, *args, **kwargs):
        self._rng.seed(derive_component_seed(self.settings["seed"], f"gate:{acquired}"))
        return self._advance(now, acquired, *args, **kwargs)


_media_namespace = {"__package__": __package__, "__spec__": spec_from_loader(__name__, loader=None)}
_finish = bind(DeliveryTrajectory.finish_episode, **_media_namespace,
    _finish_with_delivery_media=bind(CoachingTrajectory.finish_episode, **_media_namespace))


class BudgetWorker:
    """Emit a nonterminal budget boundary before dispatch of another command."""

    def __init__(self, worker, remaining=None, harvested=0):
        self.worker, self.remaining, self.harvested = worker, remaining, harvested
        self.config = worker.config

    def __getattr__(self, name):
        return getattr(self.worker, name)

    def harvest(self):
        if self.remaining is not None and self.harvested >= self.remaining:
            raise RuntimeError("physical budget already exhausted")
        result = self.worker.harvest()
        self.harvested += 1
        if self.harvested == self.remaining and not (result.terminated or result.truncated):
            self.worker.pause()
            return replace(result, truncated=True, end_reason="budget")
        return result


class CreativityTrajectory(DeliveryTrajectory):
    def __init__(self, *args, label, acquisition, checkpoints=CHECKPOINTS, panel_count=4,
                 capture_dev=False, training_timeout=20., **kwargs):
        super().__init__(*args, label=label, **kwargs)
        self.arm = self.condition = label
        self.acquisition = acquisition
        self.checkpoints = tuple(checkpoints)
        self.panel_count = panel_count
        self.training_timeout = training_timeout
        self.capture_dev = capture_dev
        self.probe_mode = None
        self.s.setdefault("boundary_policies", {})
        self.s.setdefault("fitted_through", 0)

    def make_coach(self, evaluation):
        guided = self.arm in ("HR", "HC") and (not evaluation or self.probe_mode is not None)
        return Guidance(seed(f"{self.phase}:coaching"), condition="G" if guided else "U",
                        total=self.total, coach=create_coach())

    def simulator_config(self, environment):
        from .environment import simulator_config, FIXED_EXPOSURES
        config = simulator_config(fixed=environment)
        if environment is None:
            config = replace(config, deadline_s=self.training_timeout)
            if self.capture_dev:
                band = ("initial_A", "mid_A", "final_A")[min(2, 3*self.s["n"]//self.total)]
                # Preserve recoverable contact mode (indicated by no fixed
                # exposure); the developer reset wrapper supplies the band.
                self._dev_exposure = FIXED_EXPOSURES[band]
        return config

    def episode(self, layout_seed, *, environment=None, video=True):
        from .environment import CreativityWorker
        self._evaluation = environment is not None
        self._decision_n = self.s["n"]
        if self.acquisition:
            self.acquisition.begin(self.learner, self.s["replay"])

        def factory(config, *, run_id):
            worker = CreativityWorker(config, run_id=run_id)
            if self._evaluation:
                return worker
            if self.capture_dev:
                reset = worker.reset

                def reset_at_band(*, seed, exposure_intervals=None, training=True):
                    return reset(seed=seed, exposure_intervals=self._dev_exposure, training=training)

                worker.reset = reset_at_band
            entry = self.s["current"]["n"] if self.s["current"] else self.s["n"]
            prior = self.s["session"]["index"] if self.s["session"] else 0
            return BudgetWorker(worker, self.total - entry, prior)

        # Reuse Fix 12's capture/restore transaction without modifying the
        # historical producer or its module globals.
        episode = bind(CoachingTrajectory.episode, SimulatorWorker=factory,
            guidance_schedule=lambda n, *args, **kwargs: schedule(n))
        return episode(self, layout_seed, environment=environment, video=video)

    def make_session(self, worker, access, infer, before_submit):
        def prepare(session, observation):
            ep = self.s["current"]
            self._decision_n = ep["n"] + session._index
            return before_submit(session, observation)

        def select(observation, version):
            if self._evaluation and self.probe_mode is None:
                return infer(observation, version)
            # The prior callback would draw an independent unused action.
            # Encode once, then select the one vector used for execution.
            causal = history(observation)
            feature = self.features(causal)
            index = self._decision_n
            z, diag = self.acquisition.choose(self.learner, feature, self.arm, index,
                                             probe=self.probe_mode)
            return {"logits": z, "probabilities": torch.cat((z, z.new_zeros(1))).softmax(-1),
                    "feature": feature, "causal": causal, "model_version": version,
                    "instruction_ids": list(causal.get("coaching_instruction_ids", [[]])[0]),
                    "generated_at_s": worker.diagnostics()["simulator_time_s"],
                    "creativity": diag}

        # Fix 12 closes over the same causal history in both callbacks.
        history = dict(zip(infer.__code__.co_freevars, (c.cell_contents for c in infer.__closure__)))["history"]
        session = super().make_session(worker, access, select, prepare)
        inherited = session.next_interval

        def next_interval(*args, **kwargs):
            interval = inherited(*args, **kwargs)
            if interval.action and "creativity" in interval.action:
                interval.timing["creativity"] = interval.action["creativity"]
            interval.timing["contact"] = dict(interval.result.timing)
            return interval

        session.next_interval = next_interval
        return session

    def save(self, session=None, history=None):
        n = self.s["n"]
        ep = self.s["current"]
        if session is not None and ep and not ep["evaluation"] and n in self.checkpoints[1:-1]:
            self.s["boundary_policies"].setdefault(str(n), {
                "learner": copy.deepcopy(self.learner.state_dict()),
                "fitted_through": self.s["fitted_through"]})
        return super().save(session, history)

    def label(self):
        ep = self.s["current"]
        if ep["end_reason"] == "budget":
            if self.learner.method == "mc_replay" or ep["evaluation"]:
                raise ValueError("a budget prefix is valid only for online TD")
            ep["budget_truncated"] = True
            # This prefix can supply a one-step TD label. Keep its observed
            # next state and never mark the training-budget boundary terminal.
            row = ep["rows"][-1]
            if row["terminal"]:
                raise ValueError("budget boundary must not be terminal")
            row["truncated"] = False
            records = _label_budget_prefix(self)
            row["truncated"] = True
            return records
        return super().label()

    def finish_episode(self):
        ep = self.s["current"]
        if ep:
            from .environment import episode_geometry
            ep.update(episode_geometry(ep))
            ep["difficulty"] = ep["layout"]["curriculum"]["difficulty"]
            ep["interval_count"] = len(ep["rows"])
            ep["accepted_decisions"] = sum(r["action"] is not None for r in ep["rows"])
            ep["simulated_seconds"] = sum(r["elapsed"] for r in ep["rows"])
        return _finish(self)

    def evaluate(self):
        n = self.s["target"]
        count = 8 if n in (0, self.total) else self.panel_count
        specs = [{"environment": name, "seeds": [seed(f"{self.phase}:panel:{name}:{i}")
                  for i in range(count)]} for name in ("initial_A", "final_A")]
        boundary = self.s["boundary_policies"].get(str(n))
        if boundary and "after_evaluation" not in self.s:
            self.s["after_evaluation"] = copy.deepcopy(self.learner.state_dict())
            self.learner.load_state_dict(boundary["learner"])
            self.save()
        super()._evaluate_panels(specs, frozen=False)
        for panel in self.s["evaluations"]:
            if panel["n"] == n:
                panel.update(acquired_count=n, fitted_through=boundary["fitted_through"] if boundary
                             else self.s["fitted_through"])
        self._restore_after_evaluation()
        self.save()

    def _restore_after_evaluation(self):
        if "after_evaluation" in self.s:
            self.learner.load_state_dict(self.s.pop("after_evaluation"))
            self.s["boundary_policies"].pop(str(self.s["target"]), None)

    def run(self):
        if self.s["stage"] != "evaluate":
            self._restore_after_evaluation()
        while (stage := self.s["stage"]) != "done":
            if stage == "evaluate":
                self.evaluate()
            elif stage == "collect":
                n = next((i for i in self.checkpoints if i <= self.s["n"] and not any(
                    p["n"] == i for p in self.s["evaluations"])), None)
                if n is not None and self.s["current"] is None:
                    self.s.update(stage="evaluate", target=n)
                elif self.s["n"] == self.total and self.s["current"] is None:
                    raise ValueError("completed collection has no final evaluation")
                else:
                    self.episode(derive_component_seed(self.seed, f"episode:{len(self.s['episodes'])}"))
                    self.s["stage"] = "label"
                self.save()
            elif stage == "label":
                records = self.label()
                known = {r["id"] for r in self.s["replay"]} | set(self.s["retired_ids"]) | self.initial_training_ids
                if any(r["id"] in known for r in records):
                    raise ValueError("duplicate acquisition admission")
                self.s["replay"].extend(records)
                self.s["ready"].extend(r["id"] for r in records)
                ep = self.s["current"]
                self.finish_episode()
                self.s["episodes"].append(episode_summary(ep))
                self.s["stage"] = "fit"
                self.save()
            elif stage == "fit":
                self.work()
                self.s.update(stage="collect", fitted_through=self.s["n"])
                self.save()
            else:
                raise ValueError(f"unexpected learner stage: {stage}")
        return {"condition": self.arm, "n": self.s["n"], "evaluations": self.s["evaluations"],
                "episodes": self.s["episodes"], "coaching_metrics": self.s["coaching_metrics"],
                "action_metrics": self.s["action_metrics"], "metrics": self.s["metrics"],
                "retired": len(self.s["retired_ids"]), "timings": self.s["timings"],
                "archive": self.learner.archive.diagnostics()}
