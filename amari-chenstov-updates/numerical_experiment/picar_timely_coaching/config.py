"""Fixed scientific settings and separately named Fix 8 random streams."""

from pathlib import Path

from src.seeding import derive_component_seed
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_coaching.config import fingerprints as previous_fingerprints


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/coaching-fix8-v5"
INCUMBENT = PROJECT / "cache/numerical_experiment/picar/phase3/incumbent-fix7-v6"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
TOTAL = 1024
COLLECTION = 512
MAX_HOURS = 8.
PREPARATION_HOURS = 2.75
LEARNING_HOURS = 4.75
CLOSEOUT_HOURS = .5


def seed(component):
    return derive_component_seed(198001, "plan19-fix8:" + component)


def fingerprints():
    from numerical_experiment.picar_initialization_repair.config import fingerprints as original
    result = {**previous_fingerprints(), **original()}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name != "report.py":
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    return result
