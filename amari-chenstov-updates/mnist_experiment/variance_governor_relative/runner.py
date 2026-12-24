"""Run relative spectral policies without changing the historical grid engine."""

from contextlib import contextmanager
import math

import torch

from mnist_experiment.variance_governor.runner import TreatmentStore as ParentStore, record as parent_record
from mnist_experiment.fisher_memory_stm_capacity.runner import Runner as ParentRunner, ChartStore
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.fisher_memory_grid_registration import learner as grid_learner
from mnist_experiment.fisher_memory_regression.runtime import read_json
from . import PROTOCOL
from .learner import fit


def occupation(projector_sum):
    """Participation ratio and head output exposure for a 54+54 STM chart."""
    square_trace = float(projector_sum.square().sum())
    trace = float(projector_sum.trace())
    effective = trace**2 / square_trace if square_trace else 0.
    return effective, projector_sum.diagonal()[54:].reshape(9, 6).sum(-1).tolist()


class TreatmentStore(ParentStore):
    def __init__(self, store, key, policy, rho):
        super().__init__(store, key, policy, None, 1., "relative_spectral_exact")
        self.rho = rho
        self.pending = None

    def begin(self, unit, metadata):
        if metadata.get("kind") == "grid_registration_trajectory":
            metadata = dict(metadata, governor_policy=self.policy, governor_ceiling=None,
                governor_safety=1., governor_key=self.key, governor_protocol=PROTOCOL,
                governor_backend=self.backend, rho=self.rho)
        return self.base.begin(self.unit(unit), metadata)

    def write_json(self, unit, name, value, **kwargs):
        if name == "summary.json" and "trajectory-" in unit:
            state = self.active_state
            value = dict(value, stm_effective_dimension=state["fit_records"][-1]["stm_effective_dimension"],
                stm_output_exposure=state["stm_output_exposure"], first_stm_b_update=state.get("first_stm_b_update"))
        return super().write_json(unit, name, value, **kwargs)


class ExposureStore(ChartStore):
    def save_checkpoint(self, unit, state, **kwargs):
        treated = self.base
        if treated.pending is not None and "trajectory-" in unit:
            step, projector = treated.pending
            if state["next_segment"] != step + 1 or state["fit_records"][-1]["step"] != step:
                raise ValueError("STM exposure is not associated with the accepted arrival")
            previous_count = state.get("stm_projector_steps", 0)
            if previous_count != step:
                raise ValueError("STM exposure checkpoint skipped or repeated an arrival")
            prior = state.get("stm_projector_sum")
            total = projector if prior is None else prior + projector
            state["stm_projector_sum"] = total
            state["stm_projector_steps"] = step + 1
            row = state["fit_records"][-1]
            row["stm_effective_dimension"], state["stm_output_exposure"] = occupation(total)
            if row.get("stm_b_motion", 0.) > 0. and "first_stm_b_update" not in state:
                state["first_stm_b_update"] = step
        super().save_checkpoint(unit, state, **kwargs)
        if "trajectory-" in unit:
            treated.pending = None


def record(store, unit):
    row = parent_record(store, unit)
    meta = read_json(store.unit_path(unit) / "manifest.json")["metadata"]
    row.update(protocol=PROTOCOL, rho=meta["rho"], N=row["target"],
        c_s=math.sqrt(10) if row["policy"] == "R" else 1.)
    return row


class Runner(ParentRunner):
    def __init__(self, cfg, store, *args, policy, key, rho=None, **kwargs):
        treated = TreatmentStore(store, key, policy, rho)
        super().__init__(cfg, treated, *args, **kwargs)
        self.store = ExposureStore(treated)
        self.treatment_store = treated

    @contextmanager
    def fit_binding(self):
        original = grid_learner.fit_step
        treated = self.treatment_store

        def selected_fit(*args, **kwargs):
            c_s = math.sqrt(10) if treated.policy == "R" else 1.
            accepted, diagnostics = fit(*args, **kwargs, policy=treated.policy, rho=treated.rho, c_s=c_s)
            if not diagnostics["solver_failed"]:
                step = treated.active_state["next_segment"]
                projector = diagnostics.pop("_stm_projector", None)
                k = diagnostics["governor_stm_selected"]
                if projector is None:
                    if k not in (0, 108):
                        raise ValueError("restricted fit did not return a projector")
                    projector = torch.eye(108, dtype=torch.float64) * (k > 0)
                treated.pending = step, projector.detach().to(device="cpu", dtype=torch.float64)
                diagnostics["stm_b_motion"] = diagnostics["governor_factor_b_motion"]
            else:
                diagnostics.pop("_stm_projector", None)
            return accepted, diagnostics

        grid_learner.fit_step = selected_fit
        try:
            yield
        finally:
            grid_learner.fit_step = original
            treated.pending = None

    def run_policy(self, family, replica, partition, recipe, **kwargs):
        with bindings(), self.fit_binding():
            result = super().run_chart("head_r1", family, replica, partition, recipe, **kwargs)
        return record(self.treatment_store.base, self.treatment_store.unit(result["unit_id"]))
