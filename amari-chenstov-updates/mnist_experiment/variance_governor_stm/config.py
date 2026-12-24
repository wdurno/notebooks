"""Explicit Fix 1 treatment settings; historical task and optimizer are reused."""

from dataclasses import replace
import math

from mnist_experiment.variance_governor.config import (
    REPO, FAMILY, NOTEBOOK, DATA, configuration as original_configuration,
)
from mnist_experiment.fisher_memory_stm_capacity.config import Recipe
from src.seeding import derive_component_seed
from . import PROTOCOL

ROOT = FAMILY / "fix1_stm_spectral_v4"
SEED = 2026121821
CAPS = (0, 1, 2, 4, 8, 16, 32, 64, 108)
POLICIES = ("R", "F", "F-ridge", "G", "G-ridge")
LABELS = dict(zip(POLICIES, ("Replay/EWC reference", "STM FD incumbent",
    "STM FD + ridge alternative", "STM FD + STM governor",
    "STM FD + governor + ridge alternative")))


def configuration(*, smoke=False, device="cuda"):
    return replace(original_configuration(smoke=smoke, device=device), seed=SEED)


def component_seed(seed, name):
    return derive_component_seed(seed, f"{PROTOCOL}:{name}")


def recipe(cfg, policy):
    if policy not in POLICIES:
        raise ValueError(f"unknown Fix 1 policy {policy}")
    return Recipe.from_config(cfg, "replay_ewc" if policy == "R" else "fd_replay_ewc",
        ridge=math.sqrt(10) if policy == "R" else 1.,
        strength=0. if policy == "R" else 3.34056320604949)


def settings_rows(alternative=None):
    return [dict(policy=p, label=LABELS[p], c_l=math.sqrt(10) if p == "R" else 1.,
        c_s=math.sqrt(10) if p == "R" else alternative if p.endswith("ridge") else 1.,
        governor=p.startswith("G"), fd_strength=0. if p == "R" else 3.34056320604949,
        ltm=3268, stm=108, archive_rank=64) for p in POLICIES]
