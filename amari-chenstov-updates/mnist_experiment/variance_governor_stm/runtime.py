"""Fix 1 has its own cumulative allowance, including acceptance and repairs."""

import fcntl
import math
from pathlib import Path

from mnist_experiment.variance_governor.runtime import sources as original_sources
from mnist_experiment.fisher_memory_regression.runtime import (
    RuntimeBudget, read_json, file_digest, file_bytes,
)
from mnist_experiment.combined_memory.reproduction.runtime import atomic_json
from mnist_experiment.fisher_memory.control import utc_now
from . import ALLOCATION_FAMILY
from .config import FAMILY, REPO


def sources():
    values = original_sources()
    for path in Path(__file__).parent.glob("*.py"):
        if path.name not in ("report.py", "analysis.py"):
            values[str(path.relative_to(REPO))] = file_digest(path)
    return dict(sorted(values.items()))


def charge(seconds, reason):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid preparation charge")
    FAMILY.mkdir(parents=True, exist_ok=True)
    with (FAMILY / ".fix1-preparation.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = FAMILY / "fix1_preparation_compute.json"
        value = read_json(path) if path.exists() else dict(charged_seconds=0., entries=[])
        value["charged_seconds"] += seconds
        value["entries"].append(dict(seconds=seconds, reason=reason, time=utc_now()))
        atomic_json(path, value)


def peer_seconds(root):
    total = 0.
    for peer in FAMILY.iterdir():
        if peer.resolve() == root.resolve() or not (peer / "identity.json").is_file():
            continue
        if read_json(peer / "identity.json")["identity"].get("allocation_family") != ALLOCATION_FAMILY:
            continue
        value = read_json(peer / "runtime.json")["cumulative_active_seconds"]
        lease = peer / "timing_lease.json"
        if lease.exists() and read_json(lease).get("running"):
            value = max(value, read_json(lease)["charged_until"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid peer ledger")
        total += value
    preparation = FAMILY / "fix1_preparation_compute.json"
    return total + (read_json(preparation)["charged_seconds"] if preparation.exists() else 0.)
