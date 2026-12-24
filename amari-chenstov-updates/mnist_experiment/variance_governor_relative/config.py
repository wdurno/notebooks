"""Frozen Fix 2 treatment identities and independent seed family."""

from dataclasses import replace
import math

from mnist_experiment.variance_governor_stm.config import CAPS, DATA, FAMILY, NOTEBOOK, REPO
from mnist_experiment.variance_governor.config import configuration as original_configuration
from mnist_experiment.fisher_memory_stm_capacity.config import Recipe
from src.seeding import derive_component_seed
from . import PROTOCOL

ROOT = FAMILY / "fix2_relative_spectral_v1"
HISTORICAL = FAMILY / "fix1_stm_spectral_v4"
SEED = 2026122022
RHO_GRID = (.05, .10, .20, .30, .50)
POLICIES = ("R", "F", "Frozen", "K8", "Relative G")
LABELS = dict(zip(POLICIES, ("Replay/EWC reference", "Unrestricted STM FD",
    "Permanently frozen STM", "Leading eight STM directions", "Relative spectral governor")))
FD = 3.34056320604949


def configuration(*, smoke=False, device="cuda"):
    return replace(original_configuration(smoke=smoke, device=device), seed=SEED)


def component_seed(seed, name):
    return derive_component_seed(seed, f"{PROTOCOL}:{name}")


def recipe(cfg, policy):
    if policy not in POLICIES:
        raise ValueError(f"unknown Fix 2 policy: {policy}")
    return Recipe.from_config(cfg, "replay_ewc" if policy == "R" else "fd_replay_ewc",
        ridge=math.sqrt(10) if policy == "R" else 1., strength=0. if policy == "R" else FD)


def settings_rows():
    return [dict(policy=p, label=LABELS[p], c_l=math.sqrt(10) if p == "R" else 1.,
        c_s=math.sqrt(10) if p == "R" else 1., governor=p == "Relative G",
        fd_strength=0. if p == "R" else FD, ltm=3268, stm=108, archive_rank=64) for p in POLICIES]
