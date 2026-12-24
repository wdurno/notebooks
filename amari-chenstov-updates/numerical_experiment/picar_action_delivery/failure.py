"""Seal an early runtime failure from saved episodes; never infer or train."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from numerical_experiment.picar.config import canonical_json
from numerical_experiment.picar.runtime import sha256_file
from numerical_experiment.picar.storage import RunStore, _atomic_bytes
from .config import OUTPUT, NOTEBOOK
from .readiness import summarize


FIELDS = ("episode_id", "seed", "evaluation", "environment", "phase", "condition", "n",
          "success", "end_reason", "task_return", "difficulty", "difficulty_start", "difficulty_end",
          "guidance_status", "runtime_rows", "delivery_health", "videos")


def failure_summary(episodes):
    result = summarize(episodes)
    if result["maximum_fallback_streak"] < 3:
        raise ValueError("partial panel has not established the consecutive-fallback stop condition")
    return {**result, "episode_summaries": episodes, "learning": False,
            "new_training_observations": 0, "planned_episodes": 24,
            "panel_complete": False, "early_failure": True,
            "qualification": "Stopped after the consecutive-fallback guard failed; not a completed 24-episode panel"}


def seal(root=OUTPUT, *, total_active_seconds=None):
    root = Path(root).resolve()
    if not (root/"STOP").is_file():
        raise ValueError("stop the live worker before sealing its saved diagnostic")
    parent_config = json.loads((root/"orchestration/config.json").read_text())
    # The campaign lock excludes a live scientific writer. Its checkpoint
    # remains resumable; only a new, derived diagnostic is marked complete.
    with RunStore(root/"orchestration", parent_config, resume=True,
                  checkpoint_policy="journal-v1") as parent:
        candidates = list((root/"units").glob("readiness-*/config.json"))
        if len(candidates) != 1:
            raise ValueError("expected exactly one original readiness attempt")
        source = candidates[0].parent
        episodes, receipts = [], []
        for path in sorted((source/"episodes").glob("*.pt")):
            if path.is_symlink() or path.stat().st_size > 128*1024**2:
                raise ValueError("unsafe/oversized saved diagnostic episode")
            digest = sha256_file(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if sha256_file(path) != digest:
                raise ValueError("saved diagnostic changed while reading")
            if not payload.get("complete"):
                continue
            episodes.append({key: payload[key] for key in FIELDS if key in payload})
            receipts.append({"path": str(path), "sha256": digest, "bytes": path.stat().st_size})
        result = failure_summary(episodes)
        identity = {"schema_version": 1, "version": parent_config["version"],
            "operation": "readiness", "settings": {"derived_early_failure": True},
            "source_unit": str(source), "source_config_sha256": sha256_file(source/"config.json"),
            "episodes": receipts, "producer_sha256": sha256_file(Path(__file__))}
        suffix = hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:12]
        path = root/"units"/("readiness_failure-"+suffix)
        if (path/"COMPLETED").exists():
            result = json.loads((path/"summary.json").read_text())
        else:
            with RunStore(path, identity) as store:
                store._write_root("producer.py", Path(__file__).read_bytes())
                result.update(schema_version=1, version=parent_config["version"], operation="readiness",
                    settings=identity["settings"], source_unit=str(source), unit_path=str(path),
                    source_episode_receipts=receipts)
                store.checkpoint({"source_episodes": receipts, "result": result})
                store.complete(result)
        state = parent.load_checkpoint(trusted=True)
        if total_active_seconds is not None:
            if not 0 <= total_active_seconds <= 24*3600:
                raise ValueError("invalid cumulative active-time charge")
            state["charged_seconds"] = max(state["charged_seconds"], total_active_seconds)
        state["status"] = "engineering_review_required"
        state["message"] = "Exact-output runtime failed the consecutive-fallback guard; no learning launched"
        state["readiness"] = {key: value for key, value in result.items()
                              if key not in ("episode_summaries", "source_episode_receipts")}
        if str(path) not in state["completed"]:
            state["completed"].append(str(path))
        progress = json.loads((root/"progress.json").read_text())
        progress.update(status=state["status"], message=state["message"], readiness=state["readiness"],
            charged_seconds=state["charged_seconds"], completed_units=len(state["completed"]),
            stage="readiness failed: engineering review", active_unit=None, active_progress={},
            forecast={"remaining_hours": None, "basis": "Learning forecast withdrawn pending a viable runtime"})
        state["forecast"] = progress["forecast"]
        parent.checkpoint(state, progress=progress)
        _atomic_bytes(root/"progress.json", (canonical_json(progress)+"\n").encode())
    from .report import build_notebook
    build_notebook(root, NOTEBOOK, base_notebook=root/"history.ipynb")
    return {key: result[key] for key in ("episodes", "nonstartup_intervals",
        "nonstartup_fallback_intervals", "service_p95_seconds", "service_p99_seconds", "maximum_fallback_streak")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--total-active-seconds", type=float)
    args = parser.parse_args()
    print(canonical_json(seal(args.root, total_active_seconds=args.total_active_seconds)))


if __name__ == "__main__":
    main()
