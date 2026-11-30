"""Receipt-pinned reuse of unchanged Fix7 development, never of fresh panels."""

import json
from pathlib import Path

from numerical_experiment.picar_head_rank.reuse import receipt


REUSABLE = {"original_dataset", "restoration", "parity_rollouts", "teacher_audit",
            "teacher_rollout", "collection", "distillation_features", "distillation", "development"}
ORCHESTRATION_FILES = {"numerical_experiment/picar_initialization_repair/campaign.py",
                       "numerical_experiment/picar_initialization_repair/config.py",
                       "numerical_experiment/picar_initialization_repair/reuse.py"}
NUMERICS = "numerical_experiment/picar_initialization_repair/numerics.py"
# Reviewed V2/V3 producer: V4 only exposes min_epochs/patience arguments; its
# default trajectory, KL, weighting and optimizer remain exactly unchanged.
COMPATIBLE_NUMERICS = {"8e7600d292d1095783126e4a3eb030600c6e4b457723739f0fdb44279c9937df",
                       "b436888c0ddf1f0684dd3ffeef463cebcd895828143ebfb4fc971dda76e6cd07"}


def resolve_reuse(root, identity):
    root = Path(root).resolve()
    config = json.loads((root / "orchestration/config.json").read_text())
    for key in ("source", "rank_source", "recipe", "model_path", "theory_sha256"):
        if config[key] != identity[key]:
            raise ValueError("development reuse changes scientific input: " + key)
    for name, expected in config["sources"].items():
        if name == NUMERICS and expected in COMPATIBLE_NUMERICS:
            continue
        if name not in ORCHESTRATION_FILES and identity["sources"].get(name) != expected:
            raise ValueError("development numerical producer changed: " + name)
    for key in ("collection", "guidance_probability", "conditions", "initialization_only",
                "reward_mode", "seeds", "fresh_episodes_per_environment", "physical_motion"):
        if config["protocol"][key] != identity["protocol"][key]:
            raise ValueError("development reuse changes protocol: " + key)
    parent = receipt(root / "orchestration")
    units = []
    for marker in sorted((root / "units").glob("*/COMPLETED")):
        path = marker.parent
        summary = json.loads((path / "summary.json").read_text())
        if summary["operation"] in REUSABLE:
            units.append({"path": str(path), "operation": summary["operation"],
                          "settings": summary["settings"], "receipt": receipt(path)})
    inherited = root / "reused_units.json"
    if inherited.exists():
        for row in json.loads(inherited.read_text())["units"]:
            if row["operation"] not in REUSABLE or receipt(row["path"]) != row["receipt"]:
                raise ValueError("inherited development receipt changed")
            if not any(u["path"] == row["path"] for u in units):
                units.append(row)
    compatibility = {"previous": config["sources"].get(NUMERICS), "current": identity["sources"].get(NUMERICS),
                     "reason": "Configurable patience and bounded long-fit reader; unchanged default fitting trajectory and objective."}
    return {"root": str(root), "parent": parent, "units": units, "numerical_compatibility": compatibility}


def lookup(reuse, operation, settings):
    matches = [row for row in reuse.get("units", [])
               if row["operation"] == operation and row["settings"] == settings]
    if len(matches) > 1:
        raise ValueError("ambiguous development reuse")
    if not matches:
        return None
    row = matches[0]
    if receipt(row["path"]) != row["receipt"]:
        raise ValueError("reused development receipt changed")
    return json.loads((Path(row["path"]) / "summary.json").read_text())
