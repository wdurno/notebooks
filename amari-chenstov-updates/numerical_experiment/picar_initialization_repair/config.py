"""Separate scientific identities and named random sources for Fix 7."""

from pathlib import Path

from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_coaching.config import selected_recipe
from src.seeding import derive_component_seed

PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/incumbent-fix7-v6"
SOURCE = PROJECT / "cache/numerical_experiment/picar/phase3/head-awac-fix5-v3"
RANK_SOURCE = PROJECT / "cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
MAX_HOURS = 10.


def seed(component):
    return derive_component_seed(196701, "plan19-fix7:" + component)


def fingerprints():
    from numerical_experiment.picar_coaching.config import fingerprints as previous
    result = previous()
    for path in Path(__file__).parent.glob("*.py"):
        if path.name != "report.py":
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    return result
