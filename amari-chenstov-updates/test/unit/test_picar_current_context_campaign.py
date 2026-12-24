from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_current_context import campaign, reuse, readiness


def test_readiness_allowance_changes_only_p95_not_other_guards():
    def episodes(duration=.9, fallback=None):
        return [{"runtime_rows": [{"fallback": fallback, "full_service_seconds": duration}]} for _ in range(24)]
    assert readiness.summarize(episodes())["passed"]
    assert not readiness.summarize(episodes(.96))["passed"]
    assert not readiness.summarize(episodes(1.01))["passed"]
    assert not readiness.summarize(episodes(fallback="inference_pending"))["passed"]
    assert not readiness.summarize(episodes()[:23])["passed"]
    cases = episodes()
    cases[0]["runtime_rows"] = [{"fallback": "inference_pending", "full_service_seconds": .9}]*3
    assert not readiness.summarize(cases)["passed"]
    assert not readiness.summarize([])["passed"]


def test_prior_charge_rejects_live_worker_and_records_sealed_ledger(tmp_path):
    path = tmp_path/"progress.json"
    path.write_text(json.dumps({"status": "engineering_review_required", "charged_seconds": 6000.}))
    result = reuse.prior_charge(tmp_path)
    assert result["charged_seconds"] == 6000.
    assert result["progress_sha256"]
    path.write_text(json.dumps({"status": "running", "charged_seconds": 6000.}))
    with pytest.raises(ValueError, match="stopped"):
        reuse.prior_charge(tmp_path)


def test_initialization_assembly_uses_new_weights_features_and_archive():
    original = {"provenance": {"version": "old"}, "parameters": "old", "heads": "old", "learner": "old"}
    archive = {"cursor": 3361, "learner": {"retired": 0, "recipe": {"rank": 64}, "archive": "new"}}
    result = reuse.assemble_source(original, {"parameters": "new"},
        {"train": [0]*3361, "validation": [0]*751}, {"selected_heads": "new"}, archive, {"selection": "new"})
    assert result["parameters"] == result["heads"] == "new"
    assert result["learner"] is archive["learner"]
    assert original["parameters"] == "old"
    assert result["provenance"]["initial_pi_used"] is False
    with pytest.raises(ValueError, match="every training history"):
        reuse.assemble_source(original, {}, {"train": [0]*3361, "validation": [0]*751}, {},
                              {**archive, "cursor": 3360}, {})


def test_software_checkpoint_resume_reuses_unit_and_charges_prior_once(tmp_path, monkeypatch):
    root, source, prior = (tmp_path/name for name in ("run", "source", "prior"))
    original = {"recipe": asdict(campaign.Recipe()), "receipts": {}}
    monkeypatch.setattr(campaign, "initialization_inputs", lambda p: (original, [], source, {}))
    monkeypatch.setattr(campaign, "prior_charge", lambda p: {"charged_seconds": 6000., "root": str(prior)})
    monkeypatch.setattr(campaign, "fingerprints", lambda: {})
    monkeypatch.setattr(campaign, "check_storage", lambda *a, **k: None)
    monkeypatch.setattr(campaign.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="passed", stderr=""))
    # The real compact notebook can be read, but this test must never write it.
    notebook = tmp_path/"results.ipynb"
    notebook.write_text('{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}')
    monkeypatch.setattr(campaign, "NOTEBOOK", notebook)
    first = campaign.run(root, source_root=source, prior_root=prior, stage="software", support_seconds=20.)
    assert first["status"] == "software_complete"
    assert 6020 <= first["charged_seconds"] < 6100
    units = list((root/"units").glob("software-*/COMPLETED"))
    assert len(units) == 1
    original_marker = units[0].read_bytes()
    second = campaign.run(root, source_root=source, prior_root=prior, stage="software", resume=True, support_seconds=20.)
    assert second["charged_seconds"] < first["charged_seconds"]+5
    assert units[0].read_bytes() == original_marker
    monkeypatch.setattr(campaign, "fingerprints", lambda: {"changed.py": "new"})
    with pytest.raises(Exception, match="config|configuration|identity"):
        campaign.run(root, source_root=source, prior_root=prior, stage="software", resume=True)


def test_completed_campaign_validates_resolved_identity_without_reopening(tmp_path, monkeypatch):
    root, source, prior = (tmp_path/name for name in ("run", "source", "prior"))
    original = {"recipe": asdict(campaign.Recipe()), "receipts": {}}
    monkeypatch.setattr(campaign, "initialization_inputs", lambda p: (original, [], source, {}))
    monkeypatch.setattr(campaign, "prior_charge", lambda p: {"charged_seconds": 1., "root": str(prior)})
    monkeypatch.setattr(campaign, "fingerprints", lambda: {})
    monkeypatch.setattr(campaign, "check_storage", lambda *a, **k: None)
    monkeypatch.setattr(campaign.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="passed", stderr=""))
    notebook = tmp_path/"results.ipynb"
    notebook.write_text('{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}')
    monkeypatch.setattr(campaign, "NOTEBOOK", notebook)
    campaign.run(root, source_root=source, prior_root=prior, stage="software")
    config = json.loads((root/"orchestration/config.json").read_text())
    with campaign.RunStore(root/"orchestration", config, resume=True, checkpoint_policy="journal-v1") as store:
        store.complete({"status": "completed", "sentinel": "sealed"})
    assert campaign.run(root, source_root=source, prior_root=prior, resume=True)["sentinel"] == "sealed"
    monkeypatch.setattr(campaign, "fingerprints", lambda: {"changed": "hash"})
    with pytest.raises(ValueError, match="identity differs"):
        campaign.run(root, source_root=source, prior_root=prior, resume=True)


def test_four_frame_lstm_recurrence_is_retained_but_external_state_rejected():
    from numerical_experiment.picar_alignment_coverage.model import CoverageStudent
    encoder = torch.nn.Module()
    encoder.hidden_size = 8
    model = CoverageStudent(encoder)
    batch = {"executed_actions": torch.zeros(1, 4, 4), "elapsed": torch.ones(1, 4, 1),
             "visual_grid": (1, 2)}
    features = torch.randn(1, 4, 3, 8, generator=torch.Generator().manual_seed(7))
    changed = features.clone()
    changed[:, 2, :2] = -changed[:, 2, :2]
    with torch.no_grad():
        baseline = model._run(batch, features)[1][0]
        other = model._run(batch, changed)[1][0]
    assert not torch.equal(baseline, other)
    with pytest.raises(ValueError, match="from zero"):
        model._run(batch, features, state=(baseline, baseline))
