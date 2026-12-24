"""Scalar-only current-context reporting, without GPU work or notebook integration."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_current_context import live_report, report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def seal(path):
    data = (path / "summary.json").read_bytes()
    config = json.loads((path / "config.json").read_bytes())
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    manifest = write(path / "manifest.json", {"status": "completed",
        "config_hash": hashlib.sha256(canonical).hexdigest(), "final_files": {
        "summary.json": {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)},
        "state.pt": {"sha256": "never-read", "bytes": 10}}})
    write(path / "COMPLETED", {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})


def unit(root, operation="software", *, name=None, sealed=True, settings=None, **fields):
    path = root / "units" / (name or operation + "-one")
    settings = {} if settings is None else settings
    write(path / "config.json", {"operation": operation, "settings": settings})
    write(path / "summary.json", {"schema_version": 1, "version": report.VERSION,
        "operation": operation, "settings": settings, "unit_path": str(path), **fields})
    if sealed:
        seal(path)
    return path


def fitting(root):
    curves = [{"epoch": epoch, "train_kl": .8 / (epoch + 1), "validation_kl": 1. / (epoch + 1),
        **{"validation_" + direction + "_" + metric: value
           for direction in ("left", "right", "straight")
           for metric, value in (("agreement", .5 + .1 * epoch), ("count", 20), ("steering_rmse", .2))}}
        for epoch in range(3)]
    return unit(root, "distillation", train_count=3361, validation_count=751, curves=curves, selected_epoch=1)


def episode(seed, **fields):
    return {"seed": seed, "episode_id": f"episode-{seed}", "success": False,
            "task_return": float(seed), "videos": [], **fields}


def trajectory(root, condition="R", offset=0., *, phase="assessment", replica=0, variant="default"):
    panels = [{"environment": environment, "n": n, "acquired_count": n + (16 if n else 0),
               "episodes": [episode(i, task_return=i + (offset if n else 0))
                            for i in range(8 if n in (0, 1024) else 4)]}
              for environment in report.ENVIRONMENTS for n in report.CHECKPOINTS]
    settings = {"condition": condition, "shape": "R" if condition == "R" else condition[:-4] if condition.endswith("-off") else "H1",
                "phase": phase, "replica": replica, "seed": 100 + replica, "variant": variant,
                "recipe": {"fd_strength": 12. if condition == "F" else 0.}}
    return unit(root, "trajectory", name=f"trajectory-{phase}-{replica}-{condition}-{variant}",
                settings=settings, n=1040, evaluations=panels)


def shown(outputs, mime="text/plain"):
    return "\n".join(o["data"].get(mime, "") for o in outputs)


def test_separate_operational_budget_displays_30_hours_and_requires_two_replicas(tmp_path):
    note = {"schema_version": 1, "version": "plan19-fix12-current-budget30-two-replicas-v1",
        "scientific_version": report.VERSION, "original_ceiling_hours": 24.,
        "absolute_ceiling_hours": 30., "scientific_hard_stop_hours": 29.,
        "closeout_reserve_hours": 1., "required_assessment_replicas": 2,
        "one_replica_fallback": False}
    path = write(tmp_path / "reporting/budget30-two-replicas-v1/protocol.json", note)
    write(tmp_path / "progress.json", {"max_hours": 24., "status": "paused"})
    snapshot = report.load_report(tmp_path)
    text = shown(report.progress_outputs(snapshot))
    assert "/ 30" in text and "two fresh paired R/O/F replicas" in text
    assert "no one-replica fallback" in text and not snapshot["complete"]
    assert json.loads((tmp_path / "progress.json").read_text())["max_hours"] == 24.
    unit(tmp_path, "selection_online", selected_shape="H1", assessment_replicas=1)
    with pytest.raises(report.ArtifactError, match="required two-replica"):
        report.load_report(tmp_path)
    path.write_text(json.dumps({**note, "absolute_ceiling_hours": 31.}))
    with pytest.raises(report.ArtifactError, match="operational budget"):
        report.load_report(tmp_path)


def test_token_repair_is_reported_from_sealed_scalars_without_loading_checkpoints(tmp_path):
    path = tmp_path / "diagnostics/tokens4096-v1"
    write(path / "config.json", {"operation": "token_allowance", "settings": {}})
    write(path / "summary.json", {"schema_version": 1,
        "version": "plan19-fix12-current-tokens4096-v1", "passed": True,
        "input_truncation": False, "previously_accepted_inputs_unchanged": True,
        "service_p95_seconds": .7, "service_p99_seconds": .8, "max_input_tokens": 2056})
    seal(path)
    (path / "state.pt").write_text("must never load checkpoint from reporting")
    snapshot = report.load_report(tmp_path)
    text = shown(report.progress_outputs(snapshot))
    assert "2048 to 4096 tokens, without truncation" in text
    assert "latency check passed" in text and "0.7" in text
    assert snapshot["units"] == [] and not snapshot["complete"]


def test_35_hour_receipt_supersedes_display_but_not_history_or_replica_requirement(tmp_path):
    old = {"schema_version": 1, "version": "plan19-fix12-current-budget30-two-replicas-v1",
        "scientific_version": report.VERSION, "original_ceiling_hours": 24.,
        "absolute_ceiling_hours": 30., "scientific_hard_stop_hours": 29.,
        "closeout_reserve_hours": 1., "required_assessment_replicas": 2, "one_replica_fallback": False}
    old_path = write(tmp_path / "reporting/budget30-two-replicas-v1/protocol.json", old)
    note = {**old, "version": "plan19-fix12-current-budget35-two-replicas-v1",
        "supersedes": old["version"], "previous_ceiling_hours": 30.,
        "absolute_ceiling_hours": 35., "scientific_hard_stop_hours": 34.}
    path = write(tmp_path / "reporting/budget35-two-replicas-v1/protocol.json", note)
    write(tmp_path / "progress.json", {"max_hours": 30., "status": "allocation_limited"})
    before = old_path.read_bytes()
    snapshot = report.load_report(tmp_path)
    text = shown(report.progress_outputs(snapshot))
    assert "/ 35" in text and "two fresh paired R/O/F replicas" in text
    assert old_path.read_bytes() == before
    assert json.loads((tmp_path / "progress.json").read_text())["max_hours"] == 30.
    unit(tmp_path, "selection_online", selected_shape="H1", assessment_replicas=1)
    with pytest.raises(report.ArtifactError, match="required two-replica"):
        report.load_report(tmp_path)
    path.write_text(json.dumps({**note, "absolute_ceiling_hours": 36.}))
    with pytest.raises(report.ArtifactError, match="35-hour operational"):
        report.load_report(tmp_path)


@pytest.fixture
def figures(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    saved = []
    monkeypatch.setattr(report, "_figure", lambda fig, caption: saved.append(fig) or report._html("", caption))
    return saved


def test_missing_root_is_pending_and_imports_no_numerical_runtime(tmp_path):
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'transformers', 'cv2', 'pybullet'}:
            raise AssertionError(fullname)
        if fullname.startswith('numerical_experiment.picar_current_context.') and fullname.rsplit('.', 1)[1] not in {'report', 'live_report'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_current_context import report, live_report
snapshot = report.load_report(sys.argv[1])
assert not snapshot['complete']
assert 'pending' in report.conclusion(snapshot)
assert len(report.result_outputs(snapshot)) <= 3
"""
    root = tmp_path / "absent"
    subprocess.run([sys.executable, "-c", code, str(root)], check=True, capture_output=True, text=True)
    assert not root.exists()


def test_unsealed_corrupt_summary_and_progress_are_not_scientific_evidence(tmp_path):
    path = unit(tmp_path, "readiness", sealed=False)
    (path / "summary.json").write_text("still being written")
    write(tmp_path / "progress.json", {"status": "running", "stage": "readiness",
        "charged_seconds": 5400, "max_hours": 24, "active_progress": {"episodes": 3,
        "passed": False, "curves": []}})
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    snapshot = report.load_report(tmp_path)
    assert not snapshot["complete"] and snapshot["units"] == []
    assert snapshot["pending"] == [path.name]
    text = shown(report.progress_outputs(snapshot))
    assert "1.5 / 24" in text and "readiness" in text and "Completed: 0" in text
    assert "curves" not in text and "passed" not in text
    assert "FAILED" not in report.conclusion(snapshot)
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize("operation,early", [("readiness", False), ("readiness", True), ("readiness_failure", True)])
def test_sealed_failed_readiness_is_failure_not_pending(tmp_path, figures, operation, early):
    origin = unit(tmp_path, "readiness", name="readiness-running", sealed=False)
    (origin / "clip.mp4").touch()
    unit(tmp_path, operation, name="readiness_failure-saved", passed=False, episodes=8,
         planned_episodes=24, early_failure=early, source_unit=str(origin),
         service_p95_seconds=1.073, service_p99_seconds=1.142, fallback_fraction=23 / 119,
         maximum_fallback_streak=11,
         episode_summaries=[episode(1, environment="initial_A", videos=[{"path": "clip.mp4"}])])
    snapshot = report.load_report(tmp_path)
    assert not snapshot["complete"]
    assert "Readiness FAILED (8 of 24" in report.conclusion(snapshot)
    assert "pending" not in report.conclusion(snapshot)
    assert "1.073" in shown(report.result_outputs(snapshot))
    assert len(figures) == 1
    if early:
        assert "clip.mp4" in shown(report.recording_outputs(snapshot, tmp_path), "text/html")


def test_tables_bound_rows_columns_text_and_drop_json_floatlists():
    rows = [{"row": i, "nested": {"LEAK": 1}, "floats": [1., 2.], "json": '["LEAK"]',
             "long": "x" * 1000, **{f"col-{n}": n for n in range(40)}} for i in range(50)]
    output = report._table(rows, "Compact")
    markup, text = output["data"]["text/html"], output["data"]["text/plain"]
    assert markup.count("<tr>") == report.MAX_TABLE_ROWS + 1
    assert markup.count("<th>") == report.MAX_TABLE_COLUMNS
    assert "LEAK" not in text and "floats" not in text and "nested" not in text
    assert "x" * (report.MAX_TEXT + 1) not in text
    assert "Showing 16 of 50" in text


def test_full_study_summary_allowance_remains_finite_and_enforced(tmp_path, monkeypatch):
    assert report.MAX_TOTAL_BYTES == report._delivery.MAX_TOTAL_BYTES == 512 * 1024**2
    # Observed summaries are 17--20 MiB each; allow the full paired study,
    # metadata and an optional development correction, without large fixtures.
    assert 13 * 20 * 1024**2 + 8 * 1024**2 < report.MAX_TOTAL_BYTES
    path = write(tmp_path / "progress.json", {"status": "running"})
    data = path.read_bytes()
    monkeypatch.setattr(report, "MAX_TOTAL_BYTES", len(data))
    assert report.load_report(tmp_path)["progress"]["status"] == "running"
    monkeypatch.setattr(report, "MAX_TOTAL_BYTES", len(data)-1)
    with pytest.raises(report.ArtifactError, match="total scalar artifact bound exceeded"):
        report.load_report(tmp_path)
    assert path.read_bytes() == data


def test_distillation_selection_and_live_offline_contract_are_concise(tmp_path, figures):
    fitting(tmp_path)
    unit(tmp_path, "feature_contract", passed=True, histories=22, feature_max=0.,
         old_prediction_parity_claimed=False, rows=[{"raw": "NO_RAW_ARRAYS"}])
    unit(tmp_path, "selection", selected_epoch=1)
    snapshot = report.load_report(tmp_path)
    text = shown(report.result_outputs(snapshot))
    assert "Train: 3361" in text and "Validation: 751" in text and "Selected epoch: 1" in text
    assert "Held-out direction: left" in text and "Count: 20" in text
    assert "Live/offline equivalence only" in text and "no old-weight output parity claim" in text
    assert "NO_RAW_ARRAYS" not in text
    assert len(figures) == 2
    assert list(figures[0].axes[0].lines[-1].get_xdata()) == [1]


def test_initialization_selection_does_not_use_legacy_online_selection_validator(tmp_path, monkeypatch):
    unit(tmp_path, "selection", scale=4, epoch=65, validation_kl=.02, old_archive_reused=False)
    unit(tmp_path, "selection_online", selected_shape="H1", assessment_replicas=2)

    def reject_legacy_validation(*args, **kwargs):
        raise AssertionError("initialization/online selections have their own contracts")

    monkeypatch.setattr(report._delivery, "_summary", reject_legacy_validation)
    snapshot = report.load_report(tmp_path)
    assert len(snapshot["units"]) == 2
    assert snapshot["complete"] is False


def test_active_fitting_uses_only_bounded_progress_from_declared_unsealed_unit(tmp_path, figures):
    path = unit(tmp_path, "distillation", sealed=False)
    (path / "summary.json").write_text("not sealed")
    write(path / "progress.json", {"stage": "stationary KL fitting", "epoch": 2,
        "train_count": 3361, "validation_count": 751, "curves": [
            {"epoch": 0, "train_kl": 1., "validation_kl": 1.1},
            {"epoch": 2, "train_kl": .5, "validation_kl": .6}]})
    write(tmp_path / "progress.json", {"status": "running", "stage": "distillation",
         "active_unit": str(path), "active_progress": {"epoch": 1}})
    snapshot = report.load_report(tmp_path)
    text = shown(report.progress_outputs(snapshot))
    assert "epoch: 2" in text and "train_count: 3361" in text
    assert "Provisional active fitting curves" in text
    assert len(figures) == 1 and snapshot["units"] == [] and not snapshot["complete"]
    assert "Initialization Refit" not in shown(report.result_outputs(snapshot))
    write(tmp_path / "progress.json", {"active_unit": str(tmp_path / "elsewhere")})
    with pytest.raises(report.ArtifactError, match="unsafe active unit"):
        report.load_report(tmp_path)


def test_active_curve_bound_and_sealed_unit_progress_is_not_read(tmp_path, monkeypatch):
    path = fitting(tmp_path)
    (path / "progress.json").write_text("sealed unit progress is not evidence")
    write(tmp_path / "progress.json", {"active_unit": str(path)})
    assert len(report.load_report(tmp_path)["units"]) == 1
    write(tmp_path / "progress.json", {"active_progress": {"curves": [{"epoch": 0}, {"epoch": 1}]}})
    monkeypatch.setattr(report, "MAX_CURVE_ROWS", 1)
    with pytest.raises(report.ArtifactError, match="curve bound"):
        report.load_report(tmp_path)


@pytest.mark.parametrize("curves", [[1., 2.], [{"epoch": "two"}], [{"epoch": 1}, {"epoch": 1}],
                                    [{"epoch": 1, "validation_kl": [1., 2.]}]])
def test_malformed_active_curve_preview_fails_explicitly(tmp_path, curves):
    write(tmp_path / "progress.json", {"status": "running", "active_progress": {"curves": curves}})
    with pytest.raises(report.ArtifactError, match="curves|curve|epoch"):
        report.load_report(tmp_path)


@pytest.mark.parametrize("distinct", [False, True])
def test_development_retention_correction_variant_identity(tmp_path, distinct):
    first = trajectory(tmp_path, "F")
    for name, variant in (("original", "default"), ("correction", "retention_correction" if distinct else "default")):
        summary = json.loads((first / "summary.json").read_text())
        settings = {**summary["settings"], "phase": "development", "variant": variant}
        unit(tmp_path, "trajectory", name="trajectory-" + name, settings=settings,
             n=summary["n"], evaluations=summary["evaluations"])
    if distinct:
        assert report.load_report(tmp_path)["completed_trajectories"] == 3
    else:
        with pytest.raises(report.ArtifactError, match="duplicate trajectory"):
            report.load_report(tmp_path)


def test_operational_failure_is_distinct_from_missing_scientific_evidence(tmp_path):
    write(tmp_path / "progress.json", {"status": "failed", "error": "producer failure"})
    text = report.conclusion(report.load_report(tmp_path))
    assert "Run FAILED" in text and "missing scientific evidence remains pending" in text


@pytest.mark.parametrize("kind", ["summary", "manifest", "marker", "schema", "operation", "selected", "symlink"])
def test_scalar_seals_and_incompatible_summaries_fail_clearly(tmp_path, kind):
    path = fitting(tmp_path)
    if kind in ("summary", "manifest"):
        with (path / (kind + ".json")).open("ab") as handle:
            handle.write(b" ")
    elif kind == "marker":
        (path / "COMPLETED").write_text("")
    elif kind == "symlink":
        (tmp_path / "units/linked").symlink_to(path, target_is_directory=True)
    else:
        summary = json.loads((path / "summary.json").read_text())
        summary[{"schema": "schema_version", "operation": "operation", "selected": "selected_epoch"}[kind]] = (
            "train" if kind == "operation" else 99)
        write(path / "summary.json", summary)
        seal(path)
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


def test_reader_never_opens_checkpoints_journals_tensor_blobs_or_media(tmp_path, monkeypatch):
    path = unit(tmp_path, passed=True)
    for name in ("state.pt", "journal.jsonl", "tensor.bin", "video.mp4"):
        (path / name).write_bytes(b"not scalar")
    original = Path.open

    def guard(path, *args, **kwargs):
        assert path.name in {"summary.json", "config.json", "manifest.json", "COMPLETED", "progress.json"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    assert len(report.load_report(tmp_path)["units"]) == 1
    monkeypatch.setattr(report, "MAX_TOTAL_BYTES", 1)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)


def test_all_operations_and_old_delivery_trajectory_shape_with_at_most_four_plots(tmp_path, figures):
    fitting(tmp_path)
    for operation in report.OPERATIONS:
        if operation not in {"trajectory", "distillation", "readiness", "readiness_failure"}:
            unit(tmp_path, operation, passed=True)
    unit(tmp_path, "readiness", episodes=24, passed=True, service_p95_seconds=.9,
         service_p99_seconds=.97, fallback_fraction=.001, maximum_fallback_streak=1)
    for condition, offset in (("R", 0.), ("O", .5), ("F", 1.)):
        trajectory(tmp_path, condition, offset)
    snapshot = report.load_report(tmp_path)
    outputs = report.result_outputs(snapshot)
    assert len(figures) == 4
    assert snapshot["completed_trajectories"] == 3
    assert "Fresh Paired Endpoints" in shown(outputs)
    assert "Paired change: 0.5" in shown(outputs)
    assert not snapshot["complete"]


def test_completed_progress_and_audit_cannot_replace_missing_evidence(tmp_path):
    unit(tmp_path, "final_audit", passed=True)
    write(tmp_path / "progress.json", {"status": "completed", "completed_units": 1,
        "completed_trajectories": 0, "planned_trajectories": 0})
    assert not report.load_report(tmp_path)["complete"]


def test_complete_scope_uses_only_parent_operations_with_optional_correction(tmp_path):
    fitting(tmp_path)
    for operation in set(report.OPERATIONS) - {"distillation", "trajectory", "selection_online", "readiness_failure"}:
        unit(tmp_path, operation, passed=True)
    unit(tmp_path, "selection_online", assessment_replicas=1, selected_shape="H1")
    for condition in ("R", "A1-off", "A2-off", "H1-off", "H2-off", "F"):
        trajectory(tmp_path, condition, phase="development")
    trajectory(tmp_path, "F", phase="development", variant="retention_correction")
    for condition in ("R", "O", "F"):
        trajectory(tmp_path, condition)
    snapshot = report.load_report(tmp_path)
    write(tmp_path / "progress.json", {"status": "completed", "completed_units": len(snapshot["units"]),
        "completed_trajectories": 10, "planned_trajectories": 10})
    assert report.load_report(tmp_path)["complete"]
    assert not {"coaching", "audit", "frozen"} & set(report.OPERATIONS)


def test_gallery_is_collapsed_outcome_environment_condition_and_three_per_leaf(tmp_path):
    episodes = [episode(i, environment="initial_A", preselected=i == 6,
                        videos=[{"path": f"clip-{i}.mp4"}]) for i in range(7)]
    path = unit(tmp_path, "readiness", episodes=7, passed=False, episode_summaries=episodes)
    for i in range(7):
        (path / f"clip-{i}.mp4").touch()
    markup = shown(report.recording_outputs(report.load_report(tmp_path), tmp_path), "text/html")
    assert " open" not in markup and markup.count(".mp4") == 3
    assert "clip-6.mp4" in markup
    assert markup.index("failure") < markup.index("initial_A") < markup.index("<summary>readiness")


def test_build_is_idempotent_and_preserves_old_cells_outputs_and_user_notes(tmp_path, figures):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    old = nbformat.v4.new_code_cell("old runtime", id="old-fix12", execution_count=42,
        metadata={"plan19_phase3_fix12": True}, outputs=[nbformat.v4.new_output("stream", name="stdout", text="Readiness FAILED\n")])
    historical = dict(nbformat.v4.new_notebook(metadata={"custom": 1}, cells=[old]))
    base = write(root / "history.ipynb", historical)
    original = base.read_bytes()
    report.build_notebook(root, output, base_notebook=base)
    first = json.loads(output.read_text())
    assert first["cells"][0] == historical["cells"][0]
    assert first["metadata"] == historical["metadata"]
    assert first["cells"][1]["metadata"][report._TAG] is True
    assert "four historical language prefills" in first["cells"][1]["source"]
    assert "persistent cross-decision state remains deferred" in first["cells"][1]["source"]
    note = dict(nbformat.v4.new_markdown_cell("Later user note", id="later"))
    first["cells"].insert(3, note)
    first["cells"].append(dict(nbformat.v4.new_markdown_cell("Last note", id="last")))
    write(output, first)
    report.build_notebook(root, output)
    second = json.loads(output.read_text())
    assert second == first
    assert base.read_bytes() == original
    assert sum(c.get("metadata", {}).get(report._TAG, False) for c in second["cells"]) == 4
    nbformat.validate(copy.deepcopy(second))


def test_sealed_fit_build_renders_png_and_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    fitting(root)
    report.build_notebook(root, output)
    original = output.read_bytes()
    book = json.loads(original)
    images = [o["data"]["image/png"] for c in book["cells"] for o in c.get("outputs", [])
              if "image/png" in o.get("data", {})]
    assert len(images) == 2 and all(len(png) > 1000 for png in images)
    report.build_notebook(root, output)
    assert output.read_bytes() == original


def test_builder_does_not_overwrite_history_or_immutable_units(tmp_path):
    root = tmp_path / "run"
    base = write(root / "history.ipynb", dict(nbformat.v4.new_notebook()))
    with pytest.raises(report.ArtifactError, match="history"):
        report.build_notebook(root, base)
    path = unit(root)
    with pytest.raises(report.ArtifactError, match="immutable"):
        report.build_notebook(root, path / "report.ipynb")


def test_heartbeat_once_handles_missing_progress_and_uses_notebook_flag(tmp_path, figures, capsys):
    output = tmp_path / "report.ipynb"
    live_report.main(["--root", str(tmp_path / "run"), "--notebook", str(output), "--once"])
    assert output.is_file()
    assert "missing / incomplete" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        live_report.main(["--interval", "0", "--once"])


def test_heartbeat_default_is_fifteen_minutes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(report, "build_notebook", lambda *a, **kw: None)

    def sleep(interval):
        calls.append(interval)
        write(tmp_path / "progress.json", {"status": "completed"})

    monkeypatch.setattr(live_report.time, "sleep", sleep)
    live_report.main(["--root", str(tmp_path), "--notebook", str(tmp_path / "report.ipynb")])
    assert calls == [900.]
