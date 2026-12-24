"""Self-contained historical task settings and Plan 20 treatment identities."""

from dataclasses import replace
import math
from pathlib import Path

from mnist_experiment.fisher_memory_stm_capacity.config import Config, Recipe
from src.seeding import derive_component_seed

from . import PROTOCOL

REPO = Path(__file__).resolve().parents[2]
FAMILY = REPO / "cache/mnist_experiment/plan20"
ORIGINAL_ROOT = FAMILY / "variance_governor_v1"
ROOT = FAMILY / "variance_governor_v2"
NOTEBOOK = REPO / "mnist_experiment/plan20_results.ipynb"
DATA = REPO / "cache/mnist_experiment/datasets"
CAPS = (0, 8, 32, 128, 512, 3376)
RATIOS = (.1, .3, 1.)
LABELS = {"A": "Replay/EWC", "B": "STM FD", "C": "Replay + governor",
          "D": "STM + governor", "Dense": "STM dense budget control"}
SEED = 2026121720
POLICIES = tuple(LABELS)


def configuration(*, smoke=False, device="cuda"):
    if smoke:
        return replace(Config.smoke_config(device), seed=SEED, novel_count=3,
                       screen_novel_count=2, reference_capacity=2, capacities=(2,),
                       reference_replay=1, replay_counts=(1,), archive_rank=64,
                       max_iter=4, max_eval=6, init_epochs=1, init_epoch_stages=(1,),
                       bootstrap_samples=100)
    cfg = Config(seed=SEED, device=device, init_epochs=45, blur_max=2.4)
    cfg.validate()
    return cfg


def recipe(cfg, policy):
    if policy not in POLICIES:
        raise ValueError(f"unknown governor policy {policy}")
    fd = policy in ("B", "D", "Dense")
    return Recipe.from_config(cfg, "fd_replay_ewc" if fd else "replay_ewc",
                              ridge=1. if fd else math.sqrt(10),
                              strength=3.34056320604949 if fd else 0.)


def component_seed(seed, name):
    return derive_component_seed(seed, f"{PROTOCOL}:{name}")


def settings_rows():
    return [dict(policy=p, label=LABELS[p], ridge_ratio=1. if p in ("B", "D", "Dense")
                 else math.sqrt(10), fd_strength=3.34056320604949 if p in ("B", "D", "Dense")
                 else 0., ltm=3268, stm=108, archive_rank=64,
                 governor=p in ("C", "D")) for p in POLICIES]

