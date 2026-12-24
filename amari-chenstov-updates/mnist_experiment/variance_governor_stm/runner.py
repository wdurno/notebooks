"""Versioned treatment wrapper around the transactional grid engine."""

from contextlib import contextmanager
import time

from mnist_experiment.variance_governor.runner import (
    TreatmentStore as OriginalStore, Runner as OriginalRunner, record as original_record,
)
from mnist_experiment.fisher_memory_stm_capacity.runner import Runner as ParentRunner, ChartStore
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration import learner as grid_learner
from . import PROTOCOL
from .learner import fit


class TreatmentStore(OriginalStore):
    def __init__(self, *args, c_s, **kwargs):
        super().__init__(*args, **kwargs)
        self.c_s = c_s

    def begin(self, unit, metadata):
        if "trajectory-" in unit:
            metadata = dict(metadata, governor_policy=self.policy, governor_ceiling=self.ceiling,
                governor_safety=self.safety, governor_key=self.key, governor_protocol=PROTOCOL,
                governor_backend="stm_spectral_schur", stm_ridge=self.c_s)
        return self.base.begin(self.unit(unit), metadata)


class AccountingStore(ChartStore):
    def save_checkpoint(self, unit, state, **kwargs):
        if "trajectory-" not in unit and self.base.initialization_observer:
            self.base.initialization_observer(unit, state)
        fits = state.get("fit_records", [])
        if ("trajectory-" in unit and not self.base.policy.startswith("G") and fits
                and not fits[-1].get("parent_measurement_accounted")):
            measured = fits[-1].get("governor_forecast_seconds", 0.)
            state["fit_seconds"] -= measured
            state["learning_seconds"] -= measured
            state["audit_seconds"] += measured
            fits[-1]["fit_seconds"] -= measured
            fits[-1]["parent_measurement_accounted"] = True
            if state.get("rows") and state["rows"][-1]["observations"] == fits[-1]["observations"]:
                state["rows"][-1]["learning_seconds"] = state["learning_seconds"]
        return super().save_checkpoint(unit, state, **kwargs)


def record(store, unit):
    result = original_record(store, unit)
    from mnist_experiment.fisher_memory_regression.runtime import read_json
    result.update(protocol=PROTOCOL,
        c_s=read_json(store.unit_path(unit)/"manifest.json")["metadata"]["stm_ridge"])
    result["N"] = result["target"]
    return result


class Runner(ParentRunner):
    initialization_observer = OriginalRunner.initialization_observer

    def __init__(self, cfg, store, source, budget, *, policy, key, c_s, ceiling=None,
                 safety=2., draws=32, on_progress=lambda **kw: None, stop_at=None):
        treated = TreatmentStore(store, key, policy, ceiling, safety, "stm_spectral_schur", c_s=c_s)
        super().__init__(cfg, treated, source, budget, on_progress=on_progress, stop_at=stop_at)
        self.store = AccountingStore(treated)
        self.treatment_store = treated
        self.policy, self.c_s, self.ceiling, self.safety, self.draws = policy, c_s, ceiling, safety, draws
        treated.initialization_observer = self.initialization_observer

    @contextmanager
    def fit_binding(self):
        previous = grid_learner.fit_step
        def selected_fit(*args, **kwargs):
            current = self.treatment_store.active_state or {}
            step, n = current.get("next_segment", 0), current.get("n", 0)
            upcoming = self._cache["plan"]["segments"][step]["novel_count"]
            batch = len(args[3])
            stratum = min(2, max(0, upcoming-1)//33)
            seen = {(f.get("governor_progression_stratum"), f.get("new_count"))
                    for f in current.get("fit_records", []) if "governor_all_open_variance" in f}
            inspect = (self.policy in ("F", "F-ridge") and
                ((stratum, batch) not in seen or upcoming > n and upcoming in
                 (1,25,50,75,100,self.cfg.novel_count)))
            accepted, diagnostics = fit(*args, **kwargs, policy=self.policy,
                c_s=self.c_s, ceiling=self.ceiling, safety=self.safety, draws=self.draws,
                inspect=inspect)
            diagnostics["governor_progression_stratum"] = stratum
            return accepted, diagnostics
        grid_learner.fit_step = selected_fit
        try:
            yield
        finally:
            grid_learner.fit_step = previous

    def run_policy(self, family, replica, partition, requested, **kwargs):
        with bindings(), self.fit_binding():
            result = super().run_chart("head_r1", family, replica, partition, requested, **kwargs)
        return record(self.treatment_store.base, self.treatment_store.unit(result["unit_id"]))
