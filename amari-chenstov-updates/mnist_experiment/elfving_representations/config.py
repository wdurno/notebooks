"""Plan 21 settings derived from the frozen grid registration configuration."""

from dataclasses import replace
from pathlib import Path

from mnist_experiment.variance_governor.config import configuration as grid_config
from mnist_experiment.fisher_memory_stm_capacity.config import Recipe


REPO = Path(__file__).resolve().parents[2]
FAMILY = REPO / "cache/mnist_experiment/plan21"
ROOT = FAMILY / "elfving_v1"
DATA = REPO / "cache/mnist_experiment/datasets"
NOTEBOOK = REPO / "mnist_experiment/plan21_results.ipynb"
ARMS = tuple("ABCDEFG")
FD = 3.34056320604949
CAP = 20 * 3600
CLOSE_RESERVE = 1800
EPSILONS = (1e-8, 1e-6, 1e-4)
RATIOS = (.01, .1, 1.)


def configuration(*, smoke=False, device="cuda"):
    cfg = grid_config(smoke=smoke, device=device)
    cfg = replace(cfg, seed=2026122121)
    if smoke:
        cfg = replace(cfg, init_size=80, init_batch=16, ramp_groups=2,
                      novel_probability=.5, fisher_chunk=2)
    cfg.validate()
    return cfg


def recipe(cfg):
    return Recipe.from_config(cfg, "fd_replay_ewc", ridge=1., strength=FD)
