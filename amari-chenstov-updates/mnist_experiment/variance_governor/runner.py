"""Treatment wrappers around the historical transactional grid runner."""

from contextlib import contextmanager
import copy
import math
import time

import torch

from mnist_experiment.fisher_memory_stm_capacity.runner import Runner as ParentRunner, ChartStore
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_stm_capacity import model as capacity_model
from mnist_experiment.fisher_memory_grid_registration import learner as grid_learner
from mnist_experiment.fisher_memory_grid_registration.runner import predict
from mnist_experiment.fisher_memory_regression.runtime import read_json
from . import PROTOCOL
from .learner import fit


class TreatmentStore:
    def __init__(self, base, key, policy, ceiling, safety,backend="diagonal"):
        self.base, self.key, self.policy = base, key, policy
        self.ceiling, self.safety = ceiling, safety
        self.backend=backend
        self.active_state = None
        self.initialization_observer = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def unit(self, unit):
        return self.key + "--" + unit if "trajectory-" in unit else unit

    def unit_path(self, unit):
        return self.base.unit_path(self.unit(unit))

    def is_complete(self, unit, **kwargs):
        return self.base.is_complete(self.unit(unit), **kwargs)

    def begin(self, unit, metadata):
        if "trajectory-" in unit:
            metadata = dict(metadata, governor_policy=self.policy, governor_ceiling=self.ceiling,
                            governor_safety=self.safety, governor_key=self.key,
                            governor_protocol=PROTOCOL,governor_backend=self.backend)
        return self.base.begin(self.unit(unit), metadata)

    def write_json(self, unit, name, value, **kwargs):
        return self.base.write_json(self.unit(unit), name, value, **kwargs)

    def write_csv(self, unit, name, value, **kwargs):
        return self.base.write_csv(self.unit(unit), name, value, **kwargs)

    def save_checkpoint(self, unit, state, **kwargs):
        if "trajectory-" in unit:
            self.active_state = state
        return self.base.save_checkpoint(self.unit(unit), state, **kwargs)

    def load_checkpoint(self, unit, **kwargs):
        state = self.base.load_checkpoint(self.unit(unit), **kwargs)
        if "trajectory-" in unit:
            self.active_state = state
        return state

    def complete(self, unit, **kwargs):
        return self.base.complete(self.unit(unit), **kwargs)

    def iter_units(self, **kwargs):
        for item in self.base.iter_units(**kwargs):
            if item["metadata"].get("kind") != "grid_registration_trajectory":
                yield item


class AccountingChartStore(ChartStore):
    def save_checkpoint(self, unit, state, **kwargs):
        if "trajectory-" not in unit and self.base.initialization_observer is not None:
            self.base.initialization_observer(unit,state)
        fits=state.get("fit_records",[])
        if ("trajectory-" in unit and self.base.policy=="B" and fits
                and not fits[-1].get("parent_measurement_accounted")):
            measured=fits[-1].get("governor_forecast_seconds",0.)
            # Apply before ChartStore copies scalar fields so live and saved
            # transaction accounting agree on subsequent updates and resume.
            state["fit_seconds"]-=measured
            state["learning_seconds"]-=measured
            state["audit_seconds"]+=measured
            fits[-1]["fit_seconds"]-=measured
            fits[-1]["parent_measurement_accounted"]=True
            if state.get("rows") and state["rows"][-1]["observations"]==fits[-1]["observations"]:
                state["rows"][-1]["learning_seconds"]=state["learning_seconds"]
        return super().save_checkpoint(unit,state,**kwargs)


def record(store, unit):
    path = store.unit_path(unit)
    meta = read_json(path / "manifest.json")["metadata"]
    return {**read_json(path / "summary.json"),
            "unit_id":unit, "physical_unit":unit, "protocol":PROTOCOL,
            "policy":meta["governor_policy"], "ceiling":meta["governor_ceiling"],
            "safety":meta["governor_safety"], "governor_key":meta["governor_key"],
            "forecast_backend":meta.get("governor_backend","diagonal"),
            "metrics":read_json(path / "metrics.json"),
            "fits":read_json(path / "fits.json"),
            "retired_audit":read_json(path / "retirement.json")["audit"]}


class Runner(ParentRunner):
    def __init__(self, cfg, store, source, budget, *, policy, key, ceiling=None,
                 safety=1., draws=32, on_progress=lambda **kw:None, stop_at=None,
                 forecast_backend="diagonal"):
        treatment_store = TreatmentStore(store, key, policy, ceiling, safety,forecast_backend)
        super().__init__(cfg, treatment_store, source, budget,
                         on_progress=on_progress, stop_at=stop_at)
        self.store=AccountingChartStore(treatment_store)
        self.treatment_store = treatment_store
        self.policy, self.ceiling, self.safety, self.draws = policy, ceiling, safety, draws
        self.forecast_backend=forecast_backend
        treatment_store.initialization_observer = self.initialization_observer

    def initialization_observer(self, unit, state):
        if state.get("stage") != "pretrain" or state.get("offset") != self.cfg.init_size:
            return
        epoch = state["epoch"] + 1
        history = state.setdefault("initialization_history", [])
        if history and history[-1]["epoch"] == epoch:
            return
        model, layout = self._model("development--grid", 0)
        # Architecture is fixed; predictions use the supplied flat state, never
        # the freshly constructed module's own initialization.
        theta = state["theta"].to(self.cfg.device)
        data = self._nominal
        values = {"epoch":epoch}
        for name, xname, yname, count in (("train", "pretrain_x", "pretrain_y", 256),
                                        ("validation", "validation_x", "validation_y", self.cfg.init_validation_size)):
            prediction = predict(model, layout, theta, data[xname][:count], self.cfg.evaluation_chunk, self.check)
            residual = prediction.double() - data[yname][:count].double()
            values[f"{name}_mse"] = float(residual.square().sum(-1).mean()/27)
            values[f"{name}_nll"] = values[f"{name}_mse"]*27/8+27*math.log(8*math.pi)
        history.append(values)

    @contextmanager
    def fit_binding(self):
        original = grid_learner.fit_step
        def selected_fit(*args, **kwargs):
            current = self.treatment_store.active_state or {}
            n = current.get("n", 0)
            # Forecast the unchanged B parent only at predeclared scale/audit
            # positions. Extra measurement uses a separate component RNG.
            step=current.get("next_segment",0)
            upcoming=self._cache["plan"]["segments"][step]["novel_count"]
            inspect = (self.policy == "B" and upcoming>n and upcoming in
                       (1,10,25,50,75,100,self.cfg.novel_count))
            accepted, diagnostics = fit(*args, **kwargs, policy=self.policy,
                ceiling=self.ceiling, safety=self.safety, draws=self.draws,
                inspect_forecast=inspect,forecast_backend=self.forecast_backend)
            previous = current.get("fit_records", [])
            prior = previous[-1].get("governor_selected_indices", []) if previous else []
            selected = diagnostics["governor_selected_indices"]
            union = len(set(prior).union(selected))
            diagnostics["governor_turnover"] = (1-len(set(prior).intersection(selected))/union) if union else 0.
            return accepted, diagnostics
        grid_learner.fit_step = selected_fit
        try:
            yield
        finally:
            grid_learner.fit_step = original

    def run_policy(self, family, replica, partition, recipe, **kwargs):
        with bindings(), self.fit_binding():
            result = super().run_chart("head_r1", family, replica, partition, recipe, **kwargs)
        return record(self.treatment_store.base, self.treatment_store.unit(result["unit_id"]))
