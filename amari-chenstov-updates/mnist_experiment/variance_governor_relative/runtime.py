"""Independent cumulative active-time accounting for Fix 2."""

from contextlib import contextmanager
import fcntl
import math
from pathlib import Path

from mnist_experiment.variance_governor_stm.runtime import sources as inherited_sources
from mnist_experiment.fisher_memory_regression.runtime import (
    RuntimeBudget, read_json, file_digest, file_bytes,
)
from mnist_experiment.combined_memory.reproduction.runtime import atomic_json
from mnist_experiment.fisher_memory.control import utc_now
from . import ALLOCATION_FAMILY
from .config import FAMILY, REPO

CAP_SECONDS = 36000.
CLOSE_RESERVE = 1800.
PREP = FAMILY / "fix2_preparation_compute.json"


def sources():
    result = inherited_sources()
    for path in Path(__file__).parent.glob("*.py"):
        if path.name != "report.py":
            result[str(path.relative_to(REPO))] = file_digest(path)
    return dict(sorted(result.items()))


@contextmanager
def writer_lock():
    FAMILY.mkdir(parents=True, exist_ok=True)
    with (FAMILY / ".fix2-family.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def charge(seconds, reason):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid preparation charge")
    with writer_lock():
        value = read_json(PREP) if PREP.exists() else dict(charged_seconds=0., entries=[])
        value["charged_seconds"] += seconds
        value["entries"].append(dict(seconds=seconds, reason=reason, time=utc_now()))
        atomic_json(PREP, value)


def peer_seconds(root):
    total = read_json(PREP)["charged_seconds"] if PREP.exists() else 0.
    if not FAMILY.exists():
        return total
    for peer in FAMILY.iterdir():
        identity = peer / "identity.json"
        if peer.resolve() == root.resolve() or not identity.is_file():
            continue
        if read_json(identity)["identity"].get("allocation_family") != ALLOCATION_FAMILY:
            continue
        runtime, lease = peer / "runtime.json", peer / "timing_lease.json"
        value = read_json(runtime)["cumulative_active_seconds"] if runtime.is_file() else 0.
        if lease.is_file():
            reservation = read_json(lease)
            if reservation["running"]:
                value = max(value, reservation["charged_until"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid Fix 2 peer ledger")
        total += value
    return total
