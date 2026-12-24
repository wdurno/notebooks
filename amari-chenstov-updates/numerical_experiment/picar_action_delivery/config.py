"""Frozen scientific scope and paired, independently named random streams."""

from pathlib import Path

from src.seeding import derive_component_seed
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_stm_shape.config import fingerprints as inherited

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2"
PREVIOUS = PROJECT / "cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2"
OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/action-delivery-fix12-v4"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
TOTAL = 1024
MAX_HOURS = 24.
SHAPES = ("R", "A1", "A2", "H1", "H2")


def seed(name):
    return derive_component_seed(199112, "plan19-fix12:" + name)


def trajectory_seed(phase, replica):
    return seed(f"trajectory:{phase}:{replica}")


def panel_seed(phase, replica, environment, index):
    return seed(f"panel:{phase}:{replica}:{environment}:{index}")


def fingerprints():
    result = inherited()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name not in ("report.py", "live_report.py"):
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    return result
