"""Local writer ownership, immutable units, and a recoverable event log."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def atomic(path, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, prefix=".write-", delete=False) as stream:
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(stream.name, path)
            sync_dir(path.parent)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def write(path, value):
    with atomic(path, "w") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A writer already owns this campaign") from error
        yield


def sealed(root, key, *, verify=False):
    unit = root / "units" / key
    if not unit.exists():
        return None
    receipt = read(unit / "COMPLETED")
    summary = unit / "summary.json"
    for name, expected in receipt.items():
        path = unit / name
        if (not path.is_file() or path.stat().st_size != expected["bytes"]
                or (verify or path == summary) and digest(path) != expected["sha256"]):
            raise RuntimeError(f"Unit checksum differs: {path}")
    return read(summary)


@contextmanager
def unit(root, key):
    units = root / "units"
    units.mkdir(exist_ok=True)
    folder = units / key
    staging = units / (".pending-" + key)
    if folder.exists():
        raise RuntimeError(f"Refusing to overwrite sealed unit {key}")
    if staging.exists():
        if staging.is_symlink():
            raise RuntimeError("Unexpected symlink at unit staging path")
        shutil.rmtree(staging)
    staging.mkdir()
    yield staging
    if not (staging / "summary.json").is_file():
        raise RuntimeError("Cannot seal without a summary")
    values = {}
    for path in staging.iterdir():
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"Not a regular artifact: {path}")
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        values[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    write(staging / "COMPLETED", values)
    os.rename(staging, folder)
    sync_dir(units)


class Events:
    def __init__(self, path):
        self.path = path
        self.ids = set()
        if path.exists():
            with path.open("r+b") as stream:
                location = 0
                for line in stream:
                    if not line.endswith(b"\n"):
                        stream.seek(location)
                        stream.truncate()
                        os.fsync(stream.fileno())
                        break
                    identity = json.loads(line)["id"]
                    if identity in self.ids:
                        raise RuntimeError(f"Duplicate durable event {identity}")
                    self.ids.add(identity)
                    location += len(line)

    def emit(self, identity, kind, phase, **values):
        if identity in self.ids:
            return
        value = {"id": identity, "type": kind, "phase": phase, "time": now(), **values}
        with self.path.open("ab") as stream:
            stream.write((json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.ids.add(identity)
