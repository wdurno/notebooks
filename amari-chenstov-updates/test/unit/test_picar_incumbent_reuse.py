"""Versioned fitting repairs reuse sealed data, not changed numerical inputs."""

import copy
import json

import pytest

from numerical_experiment.picar_initialization_repair import reuse


def test_reuse_checks_science_and_exact_settings(tmp_path, monkeypatch):
    protocol = {key: key for key in ("collection", "guidance_probability", "conditions",
        "initialization_only", "reward_mode", "seeds", "fresh_episodes_per_environment", "physical_motion")}
    identity = {key: key for key in ("source", "rank_source", "recipe", "model_path", "theory_sha256")}
    identity.update(sources={"numerics.py": "stable", next(iter(reuse.ORCHESTRATION_FILES)): "new"},
                    protocol=protocol)
    old = copy.deepcopy(identity)
    old["sources"][next(iter(reuse.ORCHESTRATION_FILES))] = "old"
    parent = tmp_path / "orchestration"
    parent.mkdir()
    (parent / "config.json").write_text(json.dumps(old))
    unit = tmp_path / "units/a"
    unit.mkdir(parents=True)
    (unit / "COMPLETED").touch()
    (unit / "summary.json").write_text(json.dumps({"operation": "collection", "settings": {"condition": "G"}}))
    monkeypatch.setattr(reuse, "receipt", lambda path: {"unit": str(path), "seal": "one"})
    index = reuse.resolve_reuse(tmp_path, identity)
    assert reuse.lookup(index, "collection", {"condition": "G"})["operation"] == "collection"
    assert reuse.lookup(index, "collection", {"condition": "U"}) is None
    changed = copy.deepcopy(identity)
    changed["sources"]["numerics.py"] = "different"
    with pytest.raises(ValueError, match="numerical producer"):
        reuse.resolve_reuse(tmp_path, changed)
    changed = copy.deepcopy(identity)
    changed["protocol"]["seeds"] = "different"
    with pytest.raises(ValueError, match="protocol"):
        reuse.resolve_reuse(tmp_path, changed)
    monkeypatch.setattr(reuse, "receipt", lambda path: {"unit": str(path), "seal": "two"})
    with pytest.raises(ValueError, match="receipt changed"):
        reuse.lookup(index, "collection", {"condition": "G"})


def test_fresh_selection_and_archive_are_never_adopted():
    assert not {"fresh", "selection", "initial_fit", "initial_archive", "final_audit"} & reuse.REUSABLE
