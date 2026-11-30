"""Fix7 artifact-only reporting acceptance; no learner, simulator, or GPU."""

import json
import hashlib
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_initialization_repair import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def progress(root, **fields):
    return write(root / "progress.json", {"version": report.VERSION, "schema_version": 1,
        "status": "running", "stage": "restoration", "completed_units": 0, "planned_units": 24,
        "charged_seconds": 720, "max_hours": 10,
        "forecast": {"remaining_hours": [3.25, 6.25]},
        "active_progress": {"condition": "G", "n": 23, "total": 512}, **fields})


def unit(root, name, operation="software", condition=None, phase=None, sealed=True, **fields):
    settings = {"condition": condition, "phase": phase, **fields.pop("settings", {})}
    value = {"version": report.VERSION, "schema_version": 1, "operation": operation,
             "settings": settings, "active_seconds": 30., **fields}
    path = root / "units" / name
    write(path / "summary.json", value)
    if sealed:
        (path / "COMPLETED").touch()
    return path


def episode(seed=0, value=2., success=False, **fields):
    return {"seed": seed, "episode_id": f"e-{seed}", "raw_return": value, "task_return": value,
            "success": success, "videos": [], **fields}


def panels(value=2., success=False):
    return [{"environment": environment, "episodes": [episode(0, value, success), episode(1, value + 1)]}
            for environment in report.ENVIRONMENTS]


def curves():
    return [{"epoch": epoch, "train_kl": 1 / (epoch + 1), "validation_kl": 2 / (epoch + 1),
             "train_original_kl": .2, "validation_original_kl": .3,
             "train_new_kl": .5, "validation_new_kl": .7,
             "train_new_left_kl": .6, "validation_new_right_kl": .8} for epoch in range(3)]


def plain(outputs):
    return "\n".join(o["data"].get("text/plain", "") for o in outputs)


@pytest.fixture(autouse=True)
def no_default_history(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DEFAULT_NOTEBOOK", tmp_path / "absent.ipynb")


def test_absent_and_incomplete_states_are_clear_without_placeholder_walls(tmp_path):
    root, output = tmp_path / "missing", tmp_path / "result.ipynb"
    report.build_notebook(root, output)
    assert not root.exists()
    book = nbformat.read(output, as_version=4)
    nbformat.validate(book)
    assert "No sealed results" in book.cells[-1].source
    assert "Provisional / incomplete" in book.cells[-1].source
    text = plain(book.cells[-2].outputs)
    assert "Initialization comparison" in text
    assert "Observed outcomes" not in text and "Gallery" not in text and "pending" not in text.lower()
    progress(root, status="paused", pause_reason="clean stop")
    path = unit(root, "unfinished", "distillation", sealed=False)
    (path / "summary.json").write_text("not even JSON")
    snapshot = report.load_report(root)
    text = plain(report.progress_outputs(snapshot))
    assert "paused" in text and "clean stop" in text and "23 / 512" in text
    assert "3.25--6.25 h" in text and "0.2" in text and "1 incomplete" in text
    assert snapshot["pending"] == ["unfinished"] and not snapshot["units"]


def test_forecast_ages_only_with_active_time_and_does_not_override_completion(tmp_path):
    progress(tmp_path, charged_seconds=3600)
    write(tmp_path / "agent_forecast.json", {"charged_seconds_at_estimate": 1800,
        "remaining_hours": [2., 4.], "basis": "measured collection cost"})
    assert report.load_report(tmp_path)["progress"]["forecast"]["remaining_hours"] == [1.5, 3.5]
    # Paused wall time adds no active charge; repeated reads do not change it.
    assert report.load_report(tmp_path)["progress"]["forecast"]["remaining_hours"] == [1.5, 3.5]
    progress(tmp_path, status="completed", charged_seconds=3600, forecast={"remaining_hours": [0., 0.]})
    assert report.load_report(tmp_path)["progress"]["forecast"]["remaining_hours"] == [0., 0.]


def test_reused_scalar_units_are_read_only_and_pinned(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    source = unit(old, "collection", "collection", "G", captures=512)
    files = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
             for name in ("summary.json", "COMPLETED")}
    write(new / "reused_units.json", {"units": [{"path": str(source), "receipt": {
        "summary_sha256": files["summary.json"], "completion_sha256": files["COMPLETED"]}}]})
    assert report.load_report(new)["units"][0]["summary"]["captures"] == 512
    (source / "summary.json").write_text("{}")
    with pytest.raises(report.ArtifactError, match="seal changed"):
        report.load_report(new)


def test_selected_plot_view_keeps_earlier_attempts_separate(tmp_path):
    chosen = {}
    for condition in ("U", "G"):
        for protocol in ("first", "repair"):
            fit = unit(tmp_path, condition + protocol, "distillation", condition,
                       settings={"protocol": protocol}, curves=curves(), selected_epoch=1)
            unit(tmp_path, condition + protocol + "dev", "development", condition, "development",
                 settings={"protocol": protocol}, evaluations=panels())
            if protocol == "repair":
                chosen[condition] = str(fit.resolve())
    unit(tmp_path, "selection", "selection", candidate_units=chosen)
    snapshot = report.load_report(tmp_path)
    main, earlier = report.selected_plot_snapshot(snapshot)
    assert len(snapshot["units"]) == 9 and len(main["units"]) == 5 and len(earlier["units"]) == 4
    assert all(u["summary"]["settings"]["protocol"] == "first" for u in earlier["units"])


def test_language_probe_is_compact_fixed_covariate_validation_evidence(tmp_path):
    root = tmp_path / "diagnostics/language-probe-v1"
    rows = [{"condition": "G", "candidate": "G:fit", "protocol": "adam001-12",
        "history_id": str(i), "cue": cue, "steer_degrees": value,
        "validation": True, "origin": "original", "representation_unchanged": True,
        "covariates_sha256": str(i)}
        for i in range(3) for cue, value in (("none", 1.), ("left", -8.), ("right", 9.), ("straighten", .2))]
    value = {"version": "fix7-fixed-image-language-probe-v1", "probe_metric_schema_version": 1,
             "status": "completed", "new_training_observations": 0, "row_count": len(rows), "rows": rows}
    write(root / "summary.json", value)
    (root / "COMPLETED").touch()
    snapshot = report.load_report(tmp_path)
    text = plain(report.language_probe_outputs(snapshot))
    assert "Initial fit" in text and "-8" in text and "9" in text
    assert "Pixels, action history and timing are fixed" in text
    assert "Fixed-image probe sources" in plain(report.diagnostic_outputs(snapshot, tmp_path))
    reviewed = tmp_path / "reviewed"
    progress(reviewed, handoff_review={"language_probe": {"unit": str(root),
        "summary_sha256": hashlib.sha256((root / "summary.json").read_bytes()).hexdigest(),
        "completion_sha256": hashlib.sha256((root / "COMPLETED").read_bytes()).hexdigest()}})
    reused = report.load_report(reviewed)
    assert reused["language_probe_root"] == str(root.resolve()) and reused["language_probe"] == value
    value["rows"][0]["covariates_sha256"] = "changed"
    write(root / "summary.json", value)
    with pytest.raises(report.ArtifactError, match="covariates"):
        report.load_report(tmp_path)


def test_historical_cells_metadata_outputs_ids_and_user_notes_survive_exactly(tmp_path):
    root, output = tmp_path / "run", tmp_path / "result.ipynb"
    history = nbformat.v4.new_notebook(metadata={"custom": {"keep": [1, 2]}}, cells=[
        nbformat.v4.new_markdown_cell("# Saved history", id="title"),
        nbformat.v4.new_code_cell("print('old')", id="plan19-phase3-fix7-progress", execution_count=19,
            metadata={"plan19_phase3_fix6_task_only": True, "custom": [1]},
            outputs=[nbformat.v4.new_output("stream", name="stdout", text="historical\n")]),
        nbformat.v4.new_markdown_cell("Prior conclusion", id="old-conclusion")])
    original = json.loads(nbformat.writes(history))
    original["cells"][1]["source"] = ["print(", "'old')"]
    base = write(root / "history.ipynb", original)
    before = base.read_bytes()
    progress(root)
    report.build_notebook(root, output, base)
    first = json.loads(output.read_text())
    assert first["cells"][1]["metadata"][report._TAG]
    assert [c for c in first["cells"] if report._TAG not in c["metadata"]] == original["cells"]
    assert "Phase 3 Fix 7: Incumbent-Preserving Initialization" in first["cells"][-3]["source"]
    addition = dict(nbformat.v4.new_markdown_cell("User annotation", id="user-note"))
    first["cells"].append(addition)
    write(output, first)
    progress(root, charged_seconds=1440)
    report.build_notebook(root, output, base)
    updated = json.loads(output.read_text())
    assert [c for c in updated["cells"] if report._TAG not in c["metadata"]] == original["cells"] + [addition]
    assert updated["metadata"] == original["metadata"]
    assert len({c["id"] for c in updated["cells"]}) == len(updated["cells"])
    assert len(updated["cells"]) == len(first["cells"])
    assert "0.4" in plain(updated["cells"][1]["outputs"])
    assert base.read_bytes() == before


def test_exact_campaign_operations_and_panel_schema_are_supported(tmp_path):
    for operation in report.OPERATIONS:
        fields = {}
        if operation == "distillation":
            fields["curves"] = curves()
        if operation in {"development", "fresh", "parity_rollouts"}:
            fields["evaluations"] = panels()
            fields["episodes"] = [e for p in fields["evaluations"] for e in p["episodes"]]
        if operation == "teacher_rollout":
            fields["episodes"] = [episode(phase="initialization")]
        unit(tmp_path, operation, operation, condition="I" if operation == "parity_rollouts" else "U",
             phase="fresh" if operation == "fresh" else "development", **fields)
    snapshot = report.load_report(tmp_path)
    assert len(snapshot["units"]) == len(report.OPERATIONS)
    rows = report.evaluation_rows(snapshot)
    assert len(rows) == 4 and all(row["Episodes"] == 2 for row in rows)
    assert {row["Phase"] for row in rows} == {"development", "fresh"}
    assert "software" in {r["Stage"] for r in report.outcome_rows(snapshot)}


def test_authoritative_parity_selection_and_final_export_readiness(tmp_path):
    unit(tmp_path, "restore", "restoration", passed=True, feature_max_error=.0001, actor_max_error=.0002,
         tolerances={"feature_atol": .0003}, rows=[{"control_max_error": .00001, "no_cue_max_error": 0.}])
    for interface, successful in (("old", True), ("new", False)):
        unit(tmp_path, interface, "parity_rollouts", "I", "development", settings={"interface": interface},
             evaluations=panels(success=successful))
    unit(tmp_path, "audit", "teacher_audit", settings={"prompt": 2}, rows=[
        {"condition": "U", "action": 0, "correct_direction": False, "seconds": .2},
        {"condition": "G", "action": 1, "correct_direction": True, "seconds": .3}])
    unit(tmp_path, "select", "selection", qualified=["G"], baseline={"initial_A": {"successes": 1}}, observed={})
    snapshot = report.load_report(tmp_path)
    rows = report.readiness_rows(snapshot)
    restoration = next(r for r in rows if r["Check"] == "Saved-output / no-cue parity")
    assert restoration["Status"] == "Passed" and "control max=1e-05" in restoration["Evidence"]
    assert {r["Check"] for r in rows} >= {"Real-time parity / old", "Real-time parity / new", "Development admission"}
    baseline = report.evaluation_rows(snapshot)
    assert len(baseline) == 2 and all(r["Successes"] == 0 and r["Unit"] == "new" for r in baseline)
    assert "ready initialization handoff" not in report.conclusion(snapshot)
    unit(tmp_path, "final", "final_audit", passed=True, exports=[{"condition": "G", "ready_for_online": True}])
    assert "ready initialization handoff for G" in report.conclusion(report.load_report(tmp_path))
    assert "No online learning" in report.conclusion(report.load_report(tmp_path))


def test_retention_screen_does_not_promote_rejected_coached_handoff(tmp_path):
    progress(tmp_path, handoff_review={"approved_conditions": ["U"]})
    unit(tmp_path, "selection", "selection", qualified=["U", "G"],
         handoff_review={"approved_conditions": ["U"]}, observed={}, baseline={})
    unit(tmp_path, "final", "final_audit", passed=True, exports=[{"condition": "U", "ready_for_online": True}])
    snapshot = report.load_report(tmp_path)
    text = report.conclusion(snapshot)
    assert "Coached G was withheld" in text and "preserved-baseline control" in text
    assert any(r["Status"] == "G withheld" for r in report.readiness_rows(snapshot))


def test_critic_health_plot_is_optional_and_does_not_claim_online_learning(tmp_path, monkeypatch):
    unit(tmp_path, "critics", "initial_fit", "U", actor_preserved=True,
         curves=[{"epoch": 1, "train_mse": 2., "validation_mse": 3.},
                 {"epoch": 2, "train_mse": 1., "validation_mse": 2.}])
    figures = []
    monkeypatch.setattr(report, "_figure", lambda figure, caption: figures.append((figure, caption)) or report._html("", caption))
    report._critic_outputs(report.load_report(tmp_path))
    assert len(figures) == 1 and "not online TD" in figures[0][1]
    assert list(figures[0][0].axes[0].lines[1].get_ydata()) == [3., 2.]


def test_fresh_pairing_distinguishes_new_and_lost_successes_and_requires_same_seeds(tmp_path):
    initial = [{"environment": "initial_A", "episodes": [episode(11, 2., True), episode(12, 4., False)]}]
    changed = [{"environment": "initial_A", "episodes": [episode(11, 1., False), episode(12, 7., True)]}]
    unit(tmp_path, "I", "fresh", "I", "fresh", evaluations=initial)
    other = unit(tmp_path, "G", "fresh", "G", "fresh", evaluations=changed)
    rows = report.paired_fresh_rows(report.load_report(tmp_path))
    assert len(rows) == 1 and rows[0]["New wins"] == rows[0]["Lost wins"] == 1
    assert rows[0]["Task return change"] == 1. and rows[0]["Layouts"] == 2
    value = json.loads((other / "summary.json").read_text())
    value["evaluations"][0]["episodes"][0]["seed"] = 99
    write(other / "summary.json", value)
    assert report.paired_fresh_rows(report.load_report(tmp_path)) == []


def test_completed_reviewed_conclusion_explains_preservation_and_tradeoff_concisely(tmp_path):
    base = panels(success=True)
    other = json.loads(json.dumps(base))
    other[0]["episodes"][1]["success"] = True
    other[1]["episodes"][0]["success"] = False
    for condition, data in (("I", base), ("U", base), ("G", other)):
        unit(tmp_path, condition, "fresh", condition, "fresh", evaluations=data)
    unit(tmp_path, "audit", "final_audit", passed=True, exports=[{"condition": "U", "ready_for_online": True}])
    progress(tmp_path, status="completed", completed_units=4, planned_units=4,
             handoff_review={"approved_conditions": ["U"]})
    text = report.conclusion(report.load_report(tmp_path))
    assert "gains and losses offset" in text and "Handoff: U only" in text
    assert "No online learning" in text and len(text.split()) < 140


def test_three_compact_plots_use_recorded_original_new_kl_and_true_denominators(tmp_path, monkeypatch):
    for condition in ("U", "G"):
        unit(tmp_path, "collect-" + condition, "collection", condition, captures=519, records=400,
             action_counts={"0": 10, "1": 0, "2": 388, "7": 2})
        unit(tmp_path, "fit-" + condition, "distillation", condition, curves=curves(), selected_epoch=1)
    for phase in ("development", "fresh"):
        for condition in report.CONDITIONS:
            unit(tmp_path, phase + condition, phase, condition, phase, evaluations=panels(success=condition == "I"))
    figures = []
    monkeypatch.setattr(report, "_figure", lambda fig, caption: figures.append((fig, caption)) or report._html("", caption))
    snapshot = report.load_report(tmp_path)
    report.result_outputs(snapshot)
    assert len(figures) == 3
    coverage, fitting, task = [fig for fig, _ in figures]
    assert any(p.get_height() == 388 for p in coverage.axes[0].patches)
    assert fitting.axes[1].get_title().endswith("Original retention")
    assert any("new_right" in line.get_label() for line in fitting.axes[2].lines)
    assert any(list(line.get_ydata()) == [.3, .3, .3] for line in fitting.axes[1].lines)
    assert len(task.axes) == 4
    assert any(t.get_text() == "1/2" for t in task.axes[1].texts)
    assert len(report.settings_rows(snapshot)) == 3


def test_condition_table_uses_selected_fit_and_does_not_pool_failed_repairs(tmp_path):
    unit(tmp_path, "collect-U", "collection", "U", captures=519)
    chosen = unit(tmp_path, "fit-U", "distillation", "U", curves=curves(), selected_epoch=1,
                  settings={"protocol": "initial"})
    unit(tmp_path, "repair-U", "distillation", "U", curves=curves(), selected_epoch=2,
         settings={"protocol": "repair"})
    unit(tmp_path, "dev-U", "development", "U", "development", evaluations=panels(success=True),
         settings={"protocol": "initial"})
    unit(tmp_path, "dev-repair-U", "development", "U", "development", evaluations=panels(success=False),
         settings={"protocol": "repair"})
    snapshot = report.load_report(tmp_path)
    assert "Multiple fits" in report.condition_outcomes(snapshot)[0]["Development successes"]
    unit(tmp_path, "selection", "selection", qualified=["U"], candidate_units={"U": str(chosen.resolve())})
    row = report.condition_outcomes(report.load_report(tmp_path))[0]
    assert row["New captures"] == 519 and row["Selected epoch"] == 1
    assert row["Development successes"] == "Initial A: 1/2; Moderate A: 1/2"
    assert "Unit" not in row and "repair" not in str(row)


def test_negative_development_selection_is_explicit_even_with_observed_panels(tmp_path):
    unit(tmp_path, "dev", "development", "G", "development", evaluations=panels())
    unit(tmp_path, "selection", "selection", qualified=[], baseline={}, observed={})
    assert "No candidate qualified" in report.conclusion(report.load_report(tmp_path))


def test_plot_notebook_roundtrip_renders_png_without_loading_runtime(tmp_path):
    root, output = tmp_path / "run", tmp_path / "result.ipynb"
    unit(root, "fit", "distillation", "G", curves=curves(), selected_epoch=1)
    report.build_notebook(root, output)
    book = nbformat.read(output, as_version=4)
    nbformat.validate(book)
    assert any(o["data"].get("image/png") for c in book.cells if c.cell_type == "code" for o in c.outputs)


def test_no_raw_json_arrays_or_checkpoint_reads_and_artifacts_unchanged(tmp_path):
    root, output = tmp_path / "run", tmp_path / "result.ipynb"
    path = unit(root, "software", status="accepted", huge_unneeded_field=["DO_NOT_PRINT" + str(i) for i in range(5000)])
    (path / "model.pt").write_bytes(b"not a valid checkpoint")
    (path / "video.mp4").write_bytes(b"not a valid video")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report.build_notebook(root, output)
    assert "DO_NOT_PRINT" not in output.read_text() and output.stat().st_size < 30_000
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_video_variants_missing_paths_and_stationary_provenance(tmp_path):
    episodes = [episode(0, success=True, camera_video="camera.mp4", topdown_video={"path": "top.mp4"}, preselected=True),
                episode(1, video="missing.mp4"), episode(2, videos=["camera.mp4", {"path": "top.mp4"}])]
    path = unit(tmp_path, "collect", "collection", "G", episodes=episodes)
    (path / "camera.mp4").touch()
    (path / "top.mp4").touch()
    outputs = report.recording_outputs(report.load_report(tmp_path), tmp_path.parent)
    markup = outputs[0]["data"]["text/html"]
    assert markup.startswith("<details>") and "teacher collection" in markup
    assert "camera.mp4" in markup and "top.mp4" in markup and "Recording unavailable" in markup
    assert "preselected=True" in markup and "initial_A (stationary collection)" in markup
    assert "0 observed" not in markup  # Both outcomes were observed, not fabricated.


def test_fisher_plot_uses_scalar_block_diagnostics_not_factor_arrays(tmp_path, monkeypatch):
    unit(tmp_path, "archive", "initial_archive", "G", allocation={
        "actor": {"trace": 3., "correlated_trace_fraction": .5, "factor_column_energy": [12345] * 100},
        "critic": {"trace": 1., "correlated_trace": .25}})
    figures = []
    monkeypatch.setattr(report, "_figure", lambda fig, note: figures.append(fig) or report._html("", note))
    report.result_outputs(report.load_report(tmp_path))
    assert len(figures) == 1
    assert [p.get_width() for p in figures[0].axes[0].patches] == [75., 25.]
    assert [p.get_width() for p in figures[0].axes[1].patches] == [50., 25.]
    assert [label.get_text() for label in figures[0].axes[0].get_yticklabels()] == ["G / actor", "G / critic"]


@pytest.mark.parametrize("kind", ["schema", "operation", "condition", "curves", "nonfinite"])
def test_incompatible_sealed_artifacts_fail_clearly(tmp_path, kind):
    path = unit(tmp_path, "bad") / "summary.json"
    value = json.loads(path.read_text())
    if kind == "schema":
        value["schema_version"] = 99
    elif kind == "operation":
        value["operation"] = "online_training"
    elif kind == "condition":
        value["settings"]["condition"] = "Z"
    elif kind == "curves":
        value["operation"] = "distillation"
    else:
        value["active_seconds"] = float("inf")
    path.write_text(json.dumps(value))
    with pytest.raises(report.ArtifactError, match="Fix 7"):
        report.load_report(tmp_path)


def test_bounds_symlinks_and_completed_output_protection(tmp_path, monkeypatch):
    root = tmp_path / "run"
    path = progress(root)
    monkeypatch.setattr(report, "MAX_PROGRESS_BYTES", 8)
    with pytest.raises(report.ArtifactError, match="size bound"):
        report.load_report(root)
    path.unlink()
    (root / "units").mkdir()
    (root / "units" / "alias").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(report.ArtifactError, match="symlinked unit"):
        report.load_report(root)
    completed = tmp_path / "completed"
    completed.mkdir()
    (completed / "COMPLETED").touch()
    with pytest.raises(report.ArtifactError, match="completed run"):
        report.build_notebook(tmp_path / "absent", completed / "report.ipynb")
    assert not (completed / "report.ipynb").exists()


def test_builder_and_generated_cells_import_no_numerical_modules(tmp_path):
    root, output = tmp_path / "run", tmp_path / "result.ipynb"
    unit(root, "software", passed=True)
    code = """
import importlib.abc
import json
from pathlib import Path
import sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        allowed = {'numerical_experiment', 'numerical_experiment.picar_initialization_repair',
                   'numerical_experiment.picar_initialization_repair.report'}
        if fullname.startswith(('torch', 'transformers', 'src.robotics', 'src.continual')) or (
                fullname.startswith('numerical_experiment') and fullname not in allowed):
            raise AssertionError('Numerical import: ' + fullname)
sys.meta_path.insert(0, Guard())
from numerical_experiment.picar_initialization_repair import report
report.DEFAULT_NOTEBOOK = Path(sys.argv[2]).parent / 'absent.ipynb'
report.build_notebook(sys.argv[1], sys.argv[2])
report.display_progress = lambda snapshot: report.progress_outputs(snapshot)
report.display_results = lambda snapshot, directory: report.result_outputs(snapshot, directory)
for cell in json.loads(Path(sys.argv[2]).read_text())['cells']:
    if cell['cell_type'] == 'code' and cell['metadata'].get(report._TAG):
        exec(cell['source'])
assert 'torch' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code, str(root), str(output)],
                            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
