"""Bounded, trusted-local reuse of the four sealed Fix10v2 initial assets.

Only the latest sealed transaction is read, never its historical journal.
No model is instantiated and no source artifact is opened for writing.
"""

import hashlib
import io
from pathlib import Path
import re

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.storage import (
    IntegrityError, STORAGE_SCHEMA_VERSION, _read_json, _safe_child, _verify_file,
)
from numerical_experiment.picar.runtime import sha256_file


SOURCE_VERSION = "plan19-phase3-fix10-v2"
SOURCE_UNITS = {
    "selection": "selection-048588f4c49b",
    "initial_fit": "initial_fit-024b721f3274",
    "initial_archive": "initial_archive-3c4c79b7bd2f",
    "features": "features-dcc37f216aa4",
}
SOURCE_TRAIN_COUNT = 3361
MAX_STATE_BYTES = 128 * 1024 * 1024


def _sealed_snapshot(path, *, weights_only):
    """Verify the completion -> CURRENT -> manifest -> payload closure."""
    import torch

    path = Path(path).absolute()
    for name in ("COMPLETED", "manifest.json", "config.json", "CURRENT.json", "summary.json"):
        _safe_child(path, name)
    marker = _read_json(path / "COMPLETED")
    manifest_path = path / "manifest.json"
    if sha256_file(manifest_path) != marker["manifest_sha256"]:
        raise IntegrityError("source completion seal mismatch")
    manifest = _read_json(manifest_path)
    config = _read_json(path / "config.json")
    config_hash = hashlib.sha256(canonical_json(config).encode()).hexdigest()
    if (manifest["status"] != "completed" or manifest["config_hash"] != config_hash
            or manifest["storage_schema_version"] != STORAGE_SCHEMA_VERSION):
        raise IntegrityError("source completion/configuration identity mismatch")
    if "summary.json" not in manifest["final_files"]:
        raise IntegrityError("source summary is not sealed")
    for name, seal in manifest["final_files"].items():
        if Path(name).name != name:
            raise IntegrityError("invalid source final artifact name")
        _verify_file(_safe_child(path, name), seal)
    current = _read_json(path / "CURRENT.json")
    if current != manifest["current"]:
        raise IntegrityError("source CURRENT differs from completion")
    commit = current["commit_id"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{32}", commit):
        raise IntegrityError("invalid source transaction identity")
    directory = _safe_child(path, "transactions/" + commit)
    _verify_file(directory / "manifest.json", current["manifest"])
    transaction = _read_json(directory / "manifest.json")
    if (transaction["commit_id"] != commit or transaction["config_hash"] != config_hash
            or transaction["storage_schema_version"] != STORAGE_SCHEMA_VERSION):
        raise IntegrityError("source transaction/configuration identity mismatch")
    seal = (transaction["recovery_state"] if "recovery_state" in transaction
            else transaction["files"]["state.pt"])
    if type(seal["bytes"]) is not int or not 0 < seal["bytes"] <= MAX_STATE_BYTES:
        raise IntegrityError("source checkpoint exceeds read bound")
    state_path = _safe_child(directory, "state.pt")
    _verify_file(state_path, seal)
    data = state_path.read_bytes()
    if len(data) != seal["bytes"] or hashlib.sha256(data).hexdigest() != seal["sha256"]:
        raise IntegrityError("source payload changed during read")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=weights_only)
    if not isinstance(state, dict):
        raise IntegrityError("source checkpoint must be a dictionary")
    receipt = {"unit": str(path), "completion_sha256": sha256_file(path / "COMPLETED"),
               "manifest_sha256": marker["manifest_sha256"], "commit_id": commit,
               "transaction_manifest": current["manifest"], "state": seal,
               "summary_sha256": sha256_file(path / "summary.json")}
    return state, receipt, config, _read_json(path / "summary.json")


def load_source(root, *, model_path=None):
    """Load only the pinned pre-online snapshots; model_path is an optional override.

    The supplied root is a trusted local Fix10v2 campaign, not an untrusted
    download. Source configurations are provenance, not runtime path defaults.
    """
    root = Path(root).absolute()
    states, receipts, configs, summaries = {}, {}, {}, {}
    for operation, name in SOURCE_UNITS.items():
        path = _safe_child(root, "units/" + name)
        state, identity, config, summary = _sealed_snapshot(path, weights_only=True)
        if (config.get("version") != SOURCE_VERSION or config.get("operation") != operation
                or summary.get("version") != SOURCE_VERSION or summary.get("operation") != operation):
            raise IntegrityError("incompatible Fix10v2 source identity: " + operation)
        states[operation], receipts[operation] = state, identity
        configs[operation], summaries[operation] = config, summary
    selected = states["selection"]
    learner = states["initial_archive"]["learner"]
    train = states["features"]["train"]
    if selected["selected"] != {"scale": 4, "epoch": 65}:
        raise IntegrityError("source is not the accepted epoch-65 fourfold selection")
    if (not isinstance(train, list) or len(train) != SOURCE_TRAIN_COUNT
            or len({row["id"] for row in train}) != SOURCE_TRAIN_COUNT
            or states["initial_archive"]["cursor"] != SOURCE_TRAIN_COUNT):
        raise IntegrityError("source must retain all 3361 unique initialization training records")
    if not isinstance(learner.get("recipe"), dict):
        raise IntegrityError("initial learner lacks its resolved recipe")
    orchestration = _safe_child(root, "orchestration/config.json")
    source_config = _read_json(orchestration) if orchestration.exists() else {}
    pinned_model = source_config.get("model_path")
    if pinned_model is not None and any(c.get("model_path") != pinned_model for c in configs.values()):
        raise IntegrityError("source orchestration model path differs from sealed unit configurations")
    return {"parameters": selected["parameters"],
            "heads": states["initial_fit"]["selected_heads"], "learner": learner,
            "train": train, "recipe": learner["recipe"], "receipts": receipts,
            "summaries": summaries, "model_path": str(model_path) if model_path is not None else pinned_model,
            "provenance": {"root": str(root), "version": SOURCE_VERSION,
                           "train_records": len(train), "configurations": configs,
                           "pinned_model_path": pinned_model,
                           "orchestration_config_sha256": sha256_file(orchestration) if source_config else None}}
