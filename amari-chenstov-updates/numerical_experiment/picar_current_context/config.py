"""A new representation, retaining the approved Fix12 learning protocol."""

from pathlib import Path

from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar_action_delivery.config import (
    PROJECT, SOURCE, NOTEBOOK, TOTAL, MAX_HOURS, SHAPES, seed, trajectory_seed,
    fingerprints as inherited,
)

OUTPUT = PROJECT / "cache/numerical_experiment/picar/phase3/current-context-fix12-v1"
PRIOR = PROJECT / "cache/numerical_experiment/picar/phase3/action-delivery-fix12-v4"
RAW_UNIT = "features_raw-277aa7d09c10"
P95_LIMIT = .95


def fingerprints():
    result = inherited()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name not in ("report.py", "live_report.py"):
            result[str(path.relative_to(PROJECT))] = sha256_file(path)
    return result
