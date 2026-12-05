"""Resolved Fix 9 contracts and separately named random streams."""

from pathlib import Path
from src.seeding import derive_component_seed
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_timely_coaching.config import fingerprints as inherited

PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/spatial-student-fix9-v3"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
TOTAL = COLLECTION = 1024
MAX_HOURS = 14.


def seed(name):
    return derive_component_seed(199091, "plan19-fix9:" + name)


def fingerprints():
    result = inherited()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name != "report.py":
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    for name in ("src/robotics/simulator.py", "src/robotics/spatial_curriculum.py"):
        path = PROJECT / name
        if path.exists():
            result[name] = sha256_file(path)
    return result
