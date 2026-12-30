"""Single-writer lifecycle for separable numerical, scene and render units."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from src.artifacts import _atomic_write_bytes, _atomic_write_json
from src.seeding import derive_component_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "cache/mathematical_art/plan25"
VIEWER_RELEASE = "viewer-descriptions-v2"


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _relative_files(directory):
    return sorted(p for p in directory.rglob("*") if p.is_file()
                  and p.name not in {"manifest.json", "COMPLETED"})


class Pause(RuntimeError):
    pass


class Campaign:
    def __init__(self, cache, run_id, settings):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
            raise ValueError("run ID must be a simple directory name")
        self.top = Path(cache).resolve()
        self.run_id = run_id
        self.root = self.top / "runs" / run_id
        self.settings = settings
        self.stop = False
        self.status = {}
        self.start = None

    def seed(self, name):
        return derive_component_seed(self.settings["seed"], "plan25/" + name)

    def path(self, kind, name):
        root = self.root if kind == "runs" else self.top / kind / self.run_id
        return root / name

    def wall(self):
        return self.prior + (time.monotonic() - self.start)

    def write_status(self, **fields):
        self.status.update(fields, heartbeat=stamp(), active_seconds=self.wall())
        _atomic_write_json(self.root / "status.json", self.status)

    def check(self, *, reserve=False):
        limit = self.settings["active_hours"]
        if not reserve:
            limit -= self.settings["reserve_hours"]
        if self.stop or (self.root / "PAUSE").exists():
            raise Pause("Owner requested a pause")
        if self.wall() >= 3600 * limit:
            raise Pause("Active wall-clock allowance reached")

    @contextmanager
    def writer(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    @contextmanager
    def open(self, resume=False):
        with self.writer():
            config = self.root / "config.json"
            if config.exists():
                if not resume:
                    raise FileExistsError("Campaign exists; pass --resume")
                if read(config) != self.settings:
                    raise ValueError("Resume configuration differs from stored configuration")
            else:
                _atomic_write_json(config, self.settings)
            ledger = self.root / "status.json"
            self.status = read(ledger) if ledger.exists() else {}
            self.prior = self.status.get("active_seconds", 0.)
            self.start = time.monotonic()
            if (self.root / "PAUSE").exists():
                if not resume:
                    raise Pause("Pause is recorded; explicitly resume to continue")
                (self.root / "PAUSE").unlink()
            self.write_status(state="running", pid=os.getpid(), run_id=self.run_id,
                              started=self.status.get("started", stamp()),
                              config_hash=digest(self.settings))
            try:
                yield
            except Pause as exc:
                self.write_status(state="paused", detail=str(exc))
                raise
            except BaseException as exc:
                self.write_status(state="incomplete", detail=str(exc))
                raise

    def verified(self, kind, name, inputs=None):
        target = self.path(kind, name)
        if not target.exists():
            return None
        if not (target / "COMPLETED").is_file():
            raise ValueError(f"Cannot use unsealed unit {target}")
        manifest = read(target / "manifest.json")
        if (manifest["schema"] != 1 or manifest["status"] != "completed"
                or manifest["config_hash"] != digest(self.settings)
                or (inputs is not None and manifest["inputs"] != inputs)
                or manifest["files"] != {str(p.relative_to(target)): file_hash(p)
                                         for p in _relative_files(target)}):
            raise ValueError(f"Stale, incompatible or corrupt unit {target}")
        return target

    @contextmanager
    def unit(self, kind, name, *, inputs=None, environment=None, seeds=None, progress=True):
        if self.verified(kind, name, inputs) is not None:
            raise FileExistsError(f"Completed unit {kind}/{name}")
        target = self.path(kind, name)
        stage = target.parent / ".incomplete" / name
        stage.mkdir(parents=True, exist_ok=True)
        identity = stage / "unit.json"
        spec = {"inputs": inputs, "config_hash": digest(self.settings),
                "kind": kind, "name": name, "seeds": seeds or {}}
        if identity.exists() and read(identity) != spec:
            raise ValueError(f"Stale partial unit {stage}")
        _atomic_write_json(identity, spec)
        attempt = time.monotonic()
        info = stage / "started.json"
        if not info.exists():
            _atomic_write_json(info, {"started_at": stamp()})
        if progress:
            self.write_status(unit=name, detail=f"Working on {name}")
        yield stage
        files = _relative_files(stage)
        if len(files) <= 2:
            raise ValueError(f"No outputs produced by {name}")
        for path in files:
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        manifest = {**spec, **read(info), "schema": 1, "environment": environment,
                    "finished_at": stamp(), "last_attempt_seconds": time.monotonic()-attempt,
                    "status": "completed",
                    "files": {str(p.relative_to(stage)): file_hash(p) for p in files}}
        _atomic_write_json(stage / "manifest.json", manifest)
        _atomic_write_bytes(stage / "COMPLETED", b"")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, target)
        descriptor = os.open(target.parent, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if progress:
            self.write_status(last_completed=f"{kind}/{name}")


def source_metadata():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "math_notebook": file_hash(ROOT / "mathematical_overview.ipynb"),
        "sources": digest({str(p.relative_to(ROOT)): file_hash(p)
                           for p in sorted(Path(__file__).parent.rglob("*"))
                           if p.suffix in {".py", ".js", ".css", ".html"}
                           and "vendor" not in p.parts}),
    }
