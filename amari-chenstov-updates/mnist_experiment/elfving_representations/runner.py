"""Bind an arm-specific initialization to the unchanged grid-registration learner."""

from contextlib import contextmanager

from mnist_experiment.fisher_memory_grid_registration import runner as grid
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import read_json
from mnist_experiment.fisher_memory_stm_capacity.model import use_chart
from mnist_experiment.fisher_memory_stm_capacity.run import bindings

from . import PROTOCOL
from .config import recipe
from .initialize import InitializationMixin


_grid_trajectory_id = grid.trajectory_id


class OnlineStore:
    def __init__(self, base):
        self.base = base
        self.treatment = {}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def begin(self, unit, metadata):
        if metadata.get("kind") == "grid_registration_trajectory":
            metadata = {**metadata, **self.treatment}
        return self.base.begin(unit, metadata)


def record(store, unit):
    path = store.unit_path(unit)
    if not store.is_complete(unit):
        raise ValueError("cannot report an unsealed path")
    meta = read_json(path / "manifest.json")["metadata"]
    summary = read_json(path / "summary.json")
    health = read_json(store.unit_path(summary["asset_id"]) / "health.json")
    diagnostics = health.get("diagnostics") or {}
    laboratory_seconds = health["init_seconds"]
    init_seconds = laboratory_seconds
    if meta["arm"] in "ABC":
        init_seconds -= diagnostics.get("crossing_seconds", 0.)
    if meta["arm"] == "A":
        init_seconds -= diagnostics.get("schedule_seconds", 0.) + diagnostics.get("pilot_seconds", 0.)
    if init_seconds < 0:
        raise ValueError("initialization cost components exceed measured total")
    # Report records carry scalars, never the per-fit eigenspectra.
    metrics = read_json(path / "metrics.json")
    keys = ("n", "observations", "novel_mse", "base_mse", "novel_nll", "base_nll",
            "novel_accuracy1", "base_accuracy1", "learning_seconds")
    return dict(unit_id=unit, protocol=PROTOCOL, arm=meta["arm"], strength=meta["strength"],
                epsilon=meta["epsilon"], cadence=meta["cadence"], replica=meta["replica"],
                partition="pilot" if meta["family"].startswith("pilot-") else meta["partition"],
                plan_hash=meta["plan_hash"], N=meta["target"],
                asset_id=summary["asset_id"], valid=summary["valid"], summary=summary,
                metrics=[{k: row[k] for k in keys} for row in metrics],
                init_seconds=init_seconds, laboratory_init_seconds=laboratory_seconds,
                diagnostics=diagnostics,
                pilot=health.get("pilot"))


class Runner(InitializationMixin, grid.Runner):
    def __init__(self, cfg, store, *args, **kwargs):
        super().__init__(cfg, OnlineStore(store), *args, **kwargs)
        self.compression_backend = "subspace_" + cfg.device

    @contextmanager
    def treatment(self, arm, strength, epsilon, cadence, *, measure_ratios=False):
        self.arm, self.strength, self.epsilon, self.cadence = arm, strength, epsilon, cadence
        self.measure_ratios = measure_ratios
        identity = dict(protocol=PROTOCOL, arm=arm, strength=strength, epsilon=epsilon,
                        cadence=cadence, measure_ratios=measure_ratios)
        self.store.treatment = identity
        self.treatment_key = arm + "-" + content_hash(identity)[:14]
        previous = grid.trajectory_id
        grid.trajectory_id = lambda *args: self.treatment_key + "-" + _grid_trajectory_id(*args)
        try:
            with use_chart("head_r1"), bindings():
                yield
        finally:
            grid.trajectory_id = previous
            self.store.treatment = {}

    def run_arm(self, arm, strength, epsilon, cadence, partition, replica, target,
                *, parent_target=None, family=None, measure_ratios=False):
        family = family or partition
        with self.treatment(arm, strength, epsilon, cadence, measure_ratios=measure_ratios):
            row = super().run(family + "--grid", replica, partition, recipe(self.cfg),
                              target=target, parent_target=parent_target)
            return record(self.store, row["unit_id"])
