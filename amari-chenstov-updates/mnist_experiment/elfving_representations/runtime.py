"""Plan 21 source identity, shared allocation, and writer ownership."""

from contextlib import contextmanager
import fcntl
from math import isfinite
from pathlib import Path

from mnist_experiment.combined_memory.reproduction.runtime import atomic_json
from mnist_experiment.fisher_memory.control import utc_now
from mnist_experiment.fisher_memory_regression.runtime import file_digest, read_json
from mnist_experiment.fisher_memory_stm_capacity.run import sources as inherited_sources

from . import ALLOCATION_FAMILY
from .config import FAMILY, REPO


def sources():
    result = inherited_sources()
    for path in Path(__file__).parent.glob("*.py"):
        if path.name != "report.py":
            result[str(path.relative_to(REPO))] = file_digest(path)
    for name in ("analysis.py", "config.py", "__init__.py"):
        path = REPO / "mnist_experiment/variance_governor" / name
        result[str(path.relative_to(REPO))] = file_digest(path)
    return dict(sorted(result.items()))


@contextmanager
def writer_lock(family):
    family.mkdir(parents=True, exist_ok=True)
    with (family / ".writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def charge(seconds, reason, family=FAMILY):
    """Record acceptance/startup outside the per-root timing lease (under lock)."""
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("invalid preparation charge")
    path = family / "preparation.json"
    ledger = read_json(path) if path.exists() else dict(charged_seconds=0., entries=[])
    ledger["charged_seconds"] += seconds
    ledger["entries"].append(dict(seconds=seconds, reason=reason, time=utc_now()))
    atomic_json(path, ledger)


def peer_seconds(family, root):
    path = family / "preparation.json"
    total = read_json(path)["charged_seconds"] if path.is_file() else 0.
    for peer in family.iterdir():
        path = peer / "identity.json"
        if peer.resolve() == root.resolve() or not path.is_file():
            continue
        if read_json(path)["identity"].get("allocation_family") != ALLOCATION_FAMILY:
            continue
        path = peer / "runtime.json"
        used = read_json(path)["cumulative_active_seconds"] if path.is_file() else 0.
        path = peer / "timing_lease.json"
        if path.is_file() and (lease := read_json(path))["running"]:
            used = max(used, lease["charged_until"])
        if not isfinite(used) or used < 0:
            raise ValueError("invalid peer time ledger")
        total += used
    return total
