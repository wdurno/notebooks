"""Fix11 compact history adapter; RunStore remains the transaction authority.

Completed episode summaries and append-only metrics are write-once linked
Torch blobs. Each checkpoint seals only their counts/tails, plus the unchanged
live runner state. Mutable evaluation panels and session.external stay inline.
"""

import io
import os
from pathlib import Path
import re
import uuid

from numerical_experiment.picar.storage import (
    IntegrityError, _digest, _fsync_directory, _safe_child, _verify_file, _write_fsynced,
)
from .reuse import _sealed_snapshot


COMPACT_SCHEMA_VERSION = 1
COMPACT_KEY = "_picar_stm_shape_compact"
HISTORY_FIELDS = ("episodes", "metrics", "archive_metrics", "action_metrics", "coaching_metrics")
MAX_BLOB_BYTES = 32 * 1024 * 1024
MAX_HISTORY_ITEMS = 1_000_000


def _blob_path(root, seal):
    if (not isinstance(seal, dict) or set(seal) != {"sha256", "bytes"}
            or not isinstance(seal["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", seal["sha256"])
            or type(seal["bytes"]) is not int or not 0 < seal["bytes"] <= MAX_BLOB_BYTES):
        raise IntegrityError("invalid compact history reference")
    return _safe_child(Path(root), "compact/" + seal["sha256"] + ".pt")


def _read_blob(root, seal):
    import torch

    path = _blob_path(root, seal)
    if not path.is_file() or path.stat().st_size != seal["bytes"]:
        raise IntegrityError("missing/invalid compact history blob: " + str(path))
    data = path.read_bytes()
    if len(data) != seal["bytes"] or _digest(data) != seal["sha256"]:
        raise IntegrityError("compact history checksum mismatch: " + str(path))
    # The caller already opted into trusted-local RunStore loading.
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def _inflate(state, root):
    if COMPACT_KEY not in state:
        return state, {}
    envelope = state[COMPACT_KEY]
    if (not isinstance(envelope, dict) or set(envelope) != {"version", "histories"}
            or envelope["version"] != COMPACT_SCHEMA_VERSION
            or not isinstance(envelope["histories"], dict)
            or not set(envelope["histories"]).issubset(HISTORY_FIELDS)):
        raise IntegrityError("incompatible compact history schema")
    result = {k: v for k, v in state.items() if k != COMPACT_KEY}
    cache = {}
    for field, entry in envelope["histories"].items():
        if (field in result or not isinstance(entry, dict) or set(entry) != {"count", "tail", "inline"}
                or type(entry["count"]) is not int or not 0 <= entry["count"] <= MAX_HISTORY_ITEMS
                or not isinstance(entry["inline"], list)):
            raise IntegrityError("invalid compact history descriptor")
        values, references, seen = [], [], set()
        reference = entry["tail"]
        for index in range(entry["count"] - 1, -1, -1):
            path = _blob_path(root, reference)
            if path in seen:
                raise IntegrityError("cyclic compact history")
            seen.add(path)
            node = _read_blob(root, reference)
            if (not isinstance(node, dict) or set(node) != {"version", "field", "index", "previous", "value"}
                    or node["version"] != COMPACT_SCHEMA_VERSION
                    or node["field"] != field or node["index"] != index):
                raise IntegrityError("compact history field/index mismatch")
            values.append(node["value"])
            references.append(reference)
            reference = node["previous"]
        if reference is not None:
            raise IntegrityError("compact history count/tail mismatch")
        values.reverse()
        references.reverse()
        cache[field] = [(item, _version(item), seal) for item, seal in zip(values, references)]
        result[field] = values + entry["inline"]
    return result, cache


def inflate_refs(state, root):
    """Verify and inflate a trusted-local compact state (ordinary states pass through)."""
    return _inflate(state, root)[0]


def load_compact_state(unit_path):
    """Read a sealed latest snapshot without opening/replaying a RunStore journal."""
    state, _, _, _ = _sealed_snapshot(unit_path, weights_only=False)
    return inflate_refs(state, unit_path)


def _version(item):
    version = item.get("_compact_version", 0) if isinstance(item, dict) else 0
    if type(version) is not int or version < 0:
        raise ValueError("history _compact_version must be a nonnegative integer")
    return version


class CompactStore:
    """Wrap a campaign-created RunStore, never create or prune runs here.

    Historical list elements are immutable after append. Replace an element
    or increment its integer _compact_version to revise it. Identity/index/
    version caching avoids reserializing or hashing historical values on save;
    replacement/deepcopy/rollback safely rebuilds the affected suffix. Loading
    always verifies bytes afresh. Evaluation panels are deliberately NOT cached.
    """

    def __init__(self, store):
        self.store = store
        self._history_cache = {}

    def __getattr__(self, name):
        return getattr(self.store, name)

    def _put(self, node):
        import torch

        buffer = io.BytesIO()
        torch.save(node, buffer)
        data = buffer.getvalue()
        if len(data) > MAX_BLOB_BYTES:
            raise ValueError("compact history blob exceeds write bound")
        seal = {"sha256": _digest(data), "bytes": len(data)}
        path = _blob_path(self.root, seal)
        guard = self.store._local_guard
        guard.check()
        if path.exists():
            _verify_file(path, seal)
            return seal
        guard.check(len(data))
        path.parent.mkdir(exist_ok=True)
        _fsync_directory(self.root)
        temporary = path.parent / ("." + uuid.uuid4().hex + ".tmp")
        failed = False
        try:
            _write_fsynced(temporary, data)
            try:
                os.link(temporary, path)
            except FileExistsError:
                _verify_file(path, seal)
            else:
                guard.used_bytes += len(data)
            _fsync_directory(path.parent)
        except BaseException:
            failed = True
            raise
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except BaseException:
                failed = True
                raise
            finally:
                if failed:
                    self.store._refresh_local_usage()
        return seal

    def checkpoint(self, state, **kwargs):
        self.store._writable()
        if not isinstance(state, dict) or COMPACT_KEY in state:
            raise ValueError("checkpoint requires an inflated runner state dictionary")
        compact = dict(state)
        histories, cache = {}, {}
        for field in HISTORY_FIELDS:
            if field not in state:
                continue
            items = state[field]
            if not isinstance(items, list):
                raise ValueError("compact history must be a list: " + field)
            if len(items) > MAX_HISTORY_ITEMS:
                raise ValueError("compact history exceeds item bound")
            old = self._history_cache.get(field, [])
            entries, previous, unchanged = [], None, True
            for index, item in enumerate(items):
                if field == "episodes" and isinstance(item, dict) and item.get("complete") is False:
                    break
                version = _version(item)
                unchanged = (unchanged and index < len(old) and old[index][0] is item
                             and old[index][1] == version)
                seal = old[index][2] if unchanged else self._put({
                    "version": COMPACT_SCHEMA_VERSION, "field": field, "index": index,
                    "previous": previous, "value": item})
                entries.append((item, version, seal))
                previous = seal
            histories[field] = {"count": len(entries), "tail": previous, "inline": items[len(entries):]}
            cache[field] = entries
            del compact[field]
        compact[COMPACT_KEY] = {"version": COMPACT_SCHEMA_VERSION, "histories": histories}
        # Blobs are durable before RunStore can publish CURRENT. Failed saves
        # can leave orphans, but never a committed reference to unwritten data.
        try:
            commit = self.store.checkpoint(compact, **kwargs)
        except BaseException:
            self.store._refresh_local_usage()
            raise
        self._history_cache = cache
        return commit

    def load_checkpoint(self, *, trusted=False):
        state = self.store.load_checkpoint(trusted=trusted)
        if state is None:
            return None
        result, self._history_cache = _inflate(state, self.root)
        return result

    def verify_references(self):
        """Freshly verify the current reference closure for a final audit."""
        state = self.store.load_checkpoint(trusted=True)
        cache = {} if state is None else _inflate(state, self.root)[1]
        return {field: len(entries) for field, entries in cache.items()}

    def __enter__(self):
        self.store.__enter__()
        return self

    def __exit__(self, *args):
        return self.store.__exit__(*args)


CompactRunStore = CompactStore
