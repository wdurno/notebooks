"""Immutable Fix 10 contracts and independently named component seeds."""

from pathlib import Path

from src.seeding import derive_component_seed
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_spatial_student.config import fingerprints as inherited

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "cache/numerical_experiment/picar/phase3/spatial-student-fix9-v3"
OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
TOTAL, USABLE, TRAIN_MINIMUM = 1024, 4112, 3228
MAX_HOURS = 18.


def seed(name):
    return derive_component_seed(199101, "plan19-fix10:" + name)


def fingerprints():
    result = inherited()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name != "report.py":
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    return result
