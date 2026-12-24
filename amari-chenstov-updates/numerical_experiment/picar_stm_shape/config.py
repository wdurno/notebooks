"""Fixed scientific scope and independently named paired streams."""

from pathlib import Path

from src.seeding import derive_component_seed
from numerical_experiment.picar_alignment_coverage.config import fingerprints as inherited
from numerical_experiment.picar.runtime import sha256_file

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2"
OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
TOTAL = 1024
MAX_HOURS = 24.
SHAPES = ("R", "H1", "A1", "A2", "H2")
STM_COUNTS = {"R": 0, "A1": 135, "A2": 270, "H1": 455, "H2": 884}
LABELS = {"R": "Replay/EWC", "A1": "Actor r1 FD", "A2": "Actor r2 FD",
          "H1": "All r1 FD", "H2": "All r2 FD", "F-off": "Selected STM, FD off"}


def seed(name):
    return derive_component_seed(199111, "plan19-fix11:" + name)


def trajectory_seed(phase, replica):
    return seed(f"trajectory:{phase}:{replica}")


def panel_seed(phase, replica, environment, index):
    return seed(f"panel:{phase}:{replica}:{environment}:{index}")


def fingerprints():
    result = inherited()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name != "report.py":
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    return result
