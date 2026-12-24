from dataclasses import asdict
import json

import pytest

from numerical_experiment.picar_action_delivery import campaign


def test_fresh_budget_uses_selected_condition_sum_and_complete_seed_margin():
    paths = [{"active_seconds": h*3600} for h in (1, 2, 4, .2)]
    allocation = campaign.fresh_budget(*paths, 16)
    assert allocation["assessment_replicas"] == 1
    assert allocation["paired_seed_forecast_hours"] == pytest.approx(7.3*1.15)
    assert campaign.fresh_budget(*paths, 17)["assessment_replicas"] == 2
    with pytest.raises(TimeoutError):
        campaign.fresh_budget(*paths, 8)
    with pytest.raises(ValueError):
        campaign.fresh_budget(*paths[:3], {"active_seconds": 0}, 30)


def test_completed_campaign_still_validates_requested_scientific_identity(tmp_path, monkeypatch):
    root, source, previous = (tmp_path/name for name in ("run", "source", "previous"))
    orchestration = root/"orchestration"
    orchestration.mkdir(parents=True)
    (orchestration/"COMPLETED").write_text("sealed")
    (orchestration/"summary.json").write_text('{"status":"completed"}')
    monkeypatch.setattr(campaign, "receipt", lambda path: {})
    monkeypatch.setattr(campaign, "old_endpoints", lambda path: [])
    monkeypatch.setattr(campaign, "fingerprints", lambda: {"source.py": "a"})
    monkeypatch.setattr(campaign, "sha256_file", lambda path: "theory")
    from numerical_experiment.picar_stm_shape import reuse
    monkeypatch.setattr(reuse, "load_source", lambda path: {"recipe": asdict(campaign.Recipe()), "receipts": {}})
    identity = {"schema_version": 1, "version": campaign.VERSION, "sources": {"source.py": "a"},
        "source_root": str(source.resolve()), "previous_root": str(previous.resolve()),
        "reuse": {}, "previous_receipts": [], "recipe": asdict(campaign.Recipe()),
        "model_path": None, "theory_sha256": "theory", "protocol": {
            "total": campaign.TOTAL, "max_hours": campaign.MAX_HOURS, "retention_band": 1.,
            "assessment_replicas": 2, "initial_train_count": 3361,
            "runtime_strategy": "full_serial_language_exact_vision_graph_frozen_weight_cache",
            "readiness_episodes": 24, "frozen_episodes": 128,
            "development_conditions": list(campaign.SHAPES)}}
    (orchestration/"config.json").write_text(json.dumps(identity))
    assert campaign.run(root, source_root=source, previous_root=previous, resume=True)["status"] == "completed"
    monkeypatch.setattr(campaign, "fingerprints", lambda: {"source.py": "changed"})
    with pytest.raises(ValueError, match="identity differs"):
        campaign.run(root, source_root=source, previous_root=previous, resume=True)
