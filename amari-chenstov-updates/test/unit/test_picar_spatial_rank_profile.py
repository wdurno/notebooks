import math
from dataclasses import asdict
import torch

from numerical_experiment.picar_head_awac.learner import Recipe
from numerical_experiment.picar_spatial_rank_profile import measure


def test_timing_probe_reaches_full_rank_and_leaves_recipe_fixed():
    torch.set_num_threads(2)
    recipe = Recipe(rank=64, fd_strength=12.142951965332031, steps=3, integration_draws=4)
    before = asdict(recipe)
    row = measure(recipe, 64)
    assert row["rank"] == row["realized_rank"] == 64
    assert row["batch_size"] == 65 and row["ltm"] == 2209 and row["stm"] == 263
    assert row["repeats"] == 5 and asdict(recipe) == before
    assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("update_seconds", "fisher_seconds"))
