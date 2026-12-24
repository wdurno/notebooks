"""One ten-hour allowance shared by smoke runs, production, and repairs."""

import fcntl
import json
import math
from pathlib import Path

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory.control import utc_now
from mnist_experiment.fisher_memory_regression.runtime import (
    RuntimeBudget, read_json, file_digest, file_bytes,
)
from mnist_experiment.fisher_memory_stm_capacity.run import sources as inherited_sources
from mnist_experiment.combined_memory.reproduction.runtime import atomic_json
from .config import REPO, FAMILY


def sources():
    result = inherited_sources()
    for path in Path(__file__).parent.glob("*.py"):
        if path.name not in ("report.py", "analysis.py"):
            result[str(path.relative_to(REPO))] = file_digest(path)
    correlated=REPO/"mnist_experiment/variance_governor_correlated_probe.py"
    if correlated.exists():
        result[str(correlated.relative_to(REPO))]=file_digest(correlated)
    return dict(sorted(result.items()))


def charge(seconds, reason):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid external compute charge")
    FAMILY.mkdir(parents=True, exist_ok=True)
    with (FAMILY / ".preparation.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = FAMILY / "preparation_compute.json"
        value = read_json(path) if path.exists() else dict(charged_seconds=0., entries=[])
        value["charged_seconds"] += seconds
        value["entries"].append(dict(seconds=seconds, reason=reason, time=utc_now()))
        atomic_json(path, value)


def peer_seconds(root):
    total = 0.
    if FAMILY.exists():
        for peer in FAMILY.iterdir():
            if peer.resolve() == root.resolve() or not (peer / "identity.json").exists():
                continue
            identity = read_json(peer / "identity.json")["identity"]
            if identity.get("allocation_family") != "plan20":
                continue
            path = peer / "runtime.json"
            if path.exists():
                value = read_json(path)["cumulative_active_seconds"]
                lease = peer / "timing_lease.json"
                if lease.exists():
                    reservation = read_json(lease)
                    if reservation.get("running"):
                        value = max(value, reservation["charged_until"])
                total += value
        preparation = FAMILY / "preparation_compute.json"
        if preparation.exists():
            total += read_json(preparation)["charged_seconds"]
    return total

