"""Fix 8 report acceptance with small JSON artifacts, never a GPU or simulator."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_timely_coaching import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def progress(root, **fields):
    return write(root / "progress.json", {"version": report.VERSION, "schema_version": 1,
        "status": "running", "stage": "trajectory", "charged_seconds": 3600,
        "completed_units": 0, "planned_units": 16, "completed_trajectories": 0,
        "active_progress": {"n": 23, "total": 1024}, "forecast": {"remaining_hours": [4., 6.]},
        "max_hours": 8, "preparation_budget_h": 2.75, "protected_learning_h": 4.75, **fields})


def unit(root, name, operation="software", sealed=True, **fields):
    settings = fields.pop("settings", {})
    value = {"version": report.VERSION, "schema_version": 1, "operation": operation,
             "settings": settings, "active_seconds": 30., **fields}
    path = root / "units" / name
    value["unit_path"] = str(path)
    write(path / "summary.json", value)
    if sealed:
        (path / "COMPLETED").touch()
    return path


def episode(seed=0, **fields):
    return {"episode_id": f"ep-{seed}", "seed": seed, "n": seed, "task_return": float(seed),
            "raw_return": float(seed), "success": False, "difficulty_start": 0., "difficulty_end": .05,
            "videos": [], **fields}


def panels():
    return [{"n": n, "acquired_count": n + (3 if n else 0), "environment": environment,
             "episodes": [episode(i, task_return=i + n / 1024 * 10, success=i < 2)
                          for i in range(8 if n == 1024 else 4)]}
            for environment in report.ENVIRONMENTS for n in (0, 256, 512, 768, 1024)]


def trajectory(root, name="trajectory", seed=7, sealed=True, **fields):
    return unit(root, name, "trajectory", sealed=sealed,
                settings={"condition": "G", "phase": "assessment", "seed": seed, "total": 1024},
                **{"n": 1027, "evaluations": panels(), **fields})


def text(outputs, mime="text/plain"):
    return "\n".join(o["data"].get(mime, "") for o in outputs)


def sealed_files(root):
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def no_canonical_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DEFAULT_NOTEBOOK", tmp_path / "absent.ipynb")


def test_version_and_imports_are_independent_of_runtime_and_torch():
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'pybullet', 'transformers', 'cv2'}:
            raise AssertionError('runtime import: ' + fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_timely_coaching import report
assert report.VERSION == 'plan19-phase3-fix8-v1'
assert report._TAG == 'plan19_phase3_fix8'
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_missing_and_incomplete_campaigns_are_read_only(tmp_path):
    root, output = tmp_path / "missing", tmp_path / "report.ipynb"
    report.build_notebook(root, output)
    assert not root.exists()
    book = nbformat.read(output, as_version=4)
    nbformat.validate(book)
    assert "No sealed online-learning trajectories" in book.cells[-1].source
    assert "Provisional / incomplete" in book.cells[-1].source
    progress(root, status="paused", pause_reason="node borrowed")
    path = unit(root, "partial", "trajectory", sealed=False)
    (path / "summary.json").write_text("unsealed result must never be parsed")
    snapshot = report.load_report(root)
    assert snapshot["pending"] == ["partial"] and snapshot["units"] == []
    shown = text(report.progress_outputs(snapshot))
    for expected in ("paused", "node borrowed", "23 / 1024", "2.75 h", "4.75 h", "4--6 h", "0 / 2", "1 incomplete"):
        assert expected in shown
    assert "Mean task return" not in text(report.result_outputs(snapshot))


def test_completion_requires_two_full_sealed_streams_and_no_missing_units(tmp_path):
    trajectory(tmp_path, "first", seed=11)
    progress(tmp_path, status="completed", completed_units=1, planned_units=1)
    assert not report.load_report(tmp_path)["complete"]
    trajectory(tmp_path, "second", seed=12)
    progress(tmp_path, status="completed", completed_units=2, planned_units=2)
    assert report.load_report(tmp_path)["complete"]
    unit(tmp_path, "unfinished", sealed=False)
    assert not report.load_report(tmp_path)["complete"]


def test_four_cells_preserve_history_metadata_outputs_ids_and_user_notes(tmp_path):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    book = nbformat.v4.new_notebook(metadata={"custom": {"keep": 1}}, cells=[
        nbformat.v4.new_markdown_cell("# Saved history", id="title"),
        nbformat.v4.new_code_cell("print('past')", id="plan19-phase3-fix8-progress", execution_count=19,
            metadata={"plan19_phase3_fix7": True, "custom": [1]},
            outputs=[nbformat.v4.new_output("stream", name="stdout", text="historical\n")]),
        nbformat.v4.new_markdown_cell("Past conclusion", id="past")])
    original = json.loads(nbformat.writes(book))
    original["cells"][1]["source"] = ["print(", "'past')"]
    base = write(root / "history.ipynb", original)
    saved = base.read_bytes()
    progress(root)
    report.build_notebook(root, output, base_notebook=base)
    first = json.loads(output.read_text())
    assert len(first["cells"]) == len(original["cells"]) + 4
    assert first["cells"][1]["metadata"][report._TAG]
    assert [c for c in first["cells"] if not c["metadata"].get(report._TAG)] == original["cells"]
    assert "Phase 3 Fix 8: Timely" in first["cells"][-3]["source"]
    note = dict(nbformat.v4.new_markdown_cell("User note", id="user-note"))
    first["cells"].append(note)
    write(output, first)
    progress(root, charged_seconds=7200)
    report.build_notebook(root, output, base_notebook=base)
    updated = json.loads(output.read_text())
    assert [c for c in updated["cells"] if not c["metadata"].get(report._TAG)] == original["cells"] + [note]
    assert updated["metadata"] == original["metadata"]
    assert len(updated["cells"]) == len(first["cells"])
    assert len({c["id"] for c in updated["cells"]}) == len(updated["cells"])
    assert "Charged hours: 2" in text(updated["cells"][1]["outputs"])
    assert base.read_bytes() == saved


def test_collection_empty_evaluations_keeps_episodes_and_null_videos(tmp_path):
    unit(tmp_path, "collection", "collection", settings={"condition": "G"}, evaluations=[],
         episodes=[episode(0, success=True, videos=None), episode(1)])
    clips = report._clips(report.load_report(tmp_path))
    assert len(clips) == 2
    assert {c["provenance"] for c in clips} == {"teacher collection"}
    assert {c["difficulty"] for c in clips} == {"initial"}
    shown = text(report.recording_outputs(report.load_report(tmp_path), tmp_path))
    assert "teacher collection / G / initial / success: 1 selected / 1 observed" in shown
    assert "teacher collection / G / initial / failure: 1 selected / 1 observed" in shown


def test_gallery_limits_examples_highlights_corrections_and_deduplicates_media(tmp_path):
    path = unit(tmp_path, "collection", "collection", settings={"condition": "G", "seed": 7}, evaluations=[],
        episodes=[episode(i, corrective_example=i >= 4, preselected=i == 1,
                          cue_text='For the next action, steer left. <inactive>',
                          guidance_status="guidance unavailable" if i == 0 else "delivered",
                          videos=[{"path": f"media/{i}.mp4"}]) for i in range(7)])
    for i in range(7):
        (path / "media").mkdir(exist_ok=True)
        (path / f"media/{i}.mp4").write_bytes(b"not a real video; link only")
    outputs = report.recording_outputs(report.load_report(tmp_path), tmp_path)
    markup, shown = text(outputs, "text/html"), text(outputs)
    assert "failure: 3 selected / 7 observed" in shown
    assert "First Steering / Barrier Corrections: 3 selected" in shown
    assert "Preselected Regardless Of Outcome: 1 selected" in shown
    assert markup.count("1.mp4") == 1
    assert "Same recording (shown above)" in markup
    assert "3.mp4" not in markup and all(f"{i}.mp4" in markup for i in (0, 1, 2, 4, 5, 6))
    assert "&lt;inactive&gt;" in markup and "<inactive>" not in markup
    assert "guidance unavailable" in shown and "cue text/status" in markup
    assert "<details><summary>teacher collection</summary><details><summary>G</summary>" in markup


def test_common_four_curves_do_not_pool_new_endpoint_layouts(tmp_path):
    values = panels()
    for panel in values:
        if panel["n"] == 1024:
            panel["episodes"].reverse()
    trajectory(tmp_path, evaluations=values)
    snapshot = report.load_report(tmp_path)
    rows = report.evaluation_rows(snapshot)
    assert len(rows) == 10 and all(r["episodes"] == 4 for r in rows)
    endpoint = next(r for r in rows if r["n"] == 1024)
    assert endpoint["task_return"] == 11.5 and endpoint["success"] == .5
    assert endpoint["acquired_count"] == 1027
    endpoints = report.endpoint_rows(snapshot)
    assert endpoints[0]["Mean task return"] == 13.5
    assert endpoints[0]["Successes / episodes"] == "2 / 8"
    assert endpoints[0]["Change from own n=0 (common four)"] == 10
    assert endpoints[0]["Budget-averaged return (common four)"] is not None


def test_missing_checkpoint_or_layouts_never_extrapolate_auc_or_retention(tmp_path):
    values = [p for p in panels() if p["n"] != 512]
    for panel in values:
        if panel["n"] == 1024:
            panel["episodes"][0]["seed"] = 100
    trajectory(tmp_path, evaluations=values)
    snapshot = report.load_report(tmp_path)
    assert not any(r["n"] == 1024 for r in report.evaluation_rows(snapshot))
    for row in report.endpoint_rows(snapshot):
        assert row["Change from own n=0 (common four)"] is None
        assert row["Budget-averaged return (common four)"] is None


def test_partial_evaluation_preview_is_a_dashed_visual_not_sealed_evidence(tmp_path, monkeypatch):
    previews = [{"n": n, "environment": environment, "episodes": 2 if n else 4,
                 "success": .5, "raw_return": 9. + n / 256}
                for environment in report.ENVIRONMENTS for n in (0, 256)]
    active = {"n": 270, "total": 1024, "stage": "evaluate", "episodes": 8,
              "evaluation_preview": previews, "latest_fit": {"data_nll": 3.},
              "latest_episode": episode(4)}
    progress(tmp_path, active_progress=active)
    unfinished = trajectory(tmp_path, sealed=False)
    (unfinished / "summary.json").write_text("incomplete, never parse")
    write(unfinished / "progress.json", active)
    snapshot = report.load_report(tmp_path)
    figures = []
    monkeypatch.setattr(report, "_figure", lambda f, caption: figures.append((f, caption)) or report._html("", caption))
    outputs = report._preview_outputs(snapshot)
    assert report.evaluation_rows(snapshot) == [] and report.endpoint_rows(snapshot) == []
    assert "Provisional Active Unit" in text(outputs) and "Latest data NLL: 3" in text(outputs)
    assert len(figures) == 1 and "partial" in figures[0][1]
    curves = [line for line in figures[0][0].axes[0].lines if line.get_linestyle() == "--"]
    assert len(curves) == 2 and list(curves[0].get_ydata()) == [9., 10.]
    assert any(t.get_text() == "2 ep" for t in figures[0][0].axes[1].texts)
    assert "No sealed online-learning trajectories" in report.conclusion(snapshot)


def test_unit_progress_is_a_fallback_when_root_has_no_active_preview(tmp_path):
    path = unit(tmp_path, "working", sealed=False)
    write(path / "progress.json", {"n": 123, "total": 512, "stage": "collect"})
    snapshot = report.load_report(tmp_path)
    assert "Acquisitions: 123" in text(report._preview_outputs(snapshot))
    assert not snapshot["units"]


def test_geometry_rows_group_controller_and_probability_without_task_reward(tmp_path):
    unit(tmp_path, "geometry", "coach_geometry", rows=[
        {"controller": controller, "probability": p, "environment": environment,
         "success": success, "collision": not success, "diagnostic_only": True, "trace": [{"yaw": .2}]}
        for controller, p, success in (("legacy", .5, False), ("timely", .5, True), ("timely", 1., True))
        for environment in report.ENVIRONMENTS])
    unit(tmp_path, "teacher", "teacher_diagnostic", settings={"condition": "G"}, evaluations=[], episodes=[episode(0)])
    shown = text(report.result_outputs(report.load_report(tmp_path)))
    assert "Check: legacy geometry; p=0.5; Successes / episodes: 0 / 2; Mean task return: Not scored; Collisions: 2" in shown
    assert "Check: timely geometry; p=1; Successes / episodes: 2 / 2" in shown
    assert "Frozen Qwen interpretation" in shown and "0 / 0" not in shown and "yaw" not in shown


def test_distillation_prior_numeric_fields_and_selection_are_used(tmp_path, monkeypatch):
    curves = [{"epoch": e, "train_kl": .3, "validation_kl": .4,
               "validation_original_kl": .1 + e, "validation_new_kl": .2 + e,
               "validation_new_left_kl": .3 + e, "validation_new_right_kl": .4 + e,
               "validation_new_straight_kl": .5 + e, "validation_new_left_agreement": .6 + e / 10}
              for e in range(2)]
    unit(tmp_path, "fit", "distillation", curves=curves, selected_epoch=1)
    unit(tmp_path, "selection", "selection", selected_epoch=0, epoch_zero_fallback=True,
         reason="Preserve incumbent after development collapse")
    figures = []
    monkeypatch.setattr(report, "_figure", lambda f, caption: figures.append((f, caption)) or report._html("", caption))
    outputs = report._initialization_outputs(report.load_report(tmp_path))
    assert "imitation fidelity" in text(outputs)
    assert list(figures[0][0].axes[0].lines[0].get_ydata()) == [.1, 1.1]
    assert list(figures[0][0].axes[2].lines[0].get_ydata()) == [.6, .7]
    shown = text(report.result_outputs(report.load_report(tmp_path)))
    assert "Epoch-zero fallback: True" in shown and "Preserve incumbent" in shown


def test_report_never_opens_payloads_or_modifies_completed_units(tmp_path, monkeypatch):
    path = trajectory(tmp_path)
    (path / "state.pt").write_bytes(b"invalid checkpoint")
    (path / "video.mp4").write_bytes(b"invalid media")
    before = sealed_files(path)
    original = Path.open

    def guarded(self, *args, **kwargs):
        if self.is_relative_to(path):
            assert self.name == "summary.json", "report tried opening a sealed payload"
            assert not args or args[0] in ("r", "rb"), "report tried writing a sealed unit"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    report.build_notebook(tmp_path, tmp_path / "report.ipynb")
    monkeypatch.setattr(Path, "open", original)
    assert sealed_files(path) == before
    with pytest.raises(report.ArtifactError, match="completed"):
        report.build_notebook(tmp_path, path / "report.ipynb")


@pytest.mark.parametrize("field,value,match", [
    ("version", "future-v2", "version"), ("schema_version", 2, "schema"),
    ("operation", "train-from-notebook", "operation"), ("settings", [], "settings"),
    ("active_seconds", -1, "active_seconds")])
def test_incompatible_sealed_summaries_fail_clearly(tmp_path, field, value, match):
    path = unit(tmp_path, "bad")
    summary = json.loads((path / "summary.json").read_text())
    summary[field] = value
    write(path / "summary.json", summary)
    with pytest.raises(report.ArtifactError, match=match):
        report.load_report(tmp_path)


def test_bounds_nonfinite_symlinks_and_missing_sealed_summary_fail(tmp_path, monkeypatch):
    path = unit(tmp_path, "bad")
    original = (path / "summary.json").read_bytes()
    (path / "summary.json").write_text('{"value": 1e999}')
    with pytest.raises(report.ArtifactError, match="nonfinite"):
        report.load_report(tmp_path)
    (path / "summary.json").write_bytes(original)
    monkeypatch.setattr(report, "MAX_JSON_BYTES", 1)
    with pytest.raises(report.ArtifactError, match="size bound"):
        report.load_report(tmp_path)
    monkeypatch.setattr(report, "MAX_JSON_BYTES", 16 * 1024 * 1024)
    (path / "summary.json").unlink()
    with pytest.raises(report.ArtifactError, match="missing"):
        report.load_report(tmp_path)
    write(tmp_path / "external.json", {})
    (path / "summary.json").symlink_to(tmp_path / "external.json")
    with pytest.raises(report.ArtifactError, match="nonregular"):
        report.load_report(tmp_path)


def test_gallery_is_prominent_beside_plots_and_conclusions_are_qualified(tmp_path):
    trajectory(tmp_path)
    outputs = report.result_outputs(report.load_report(tmp_path), tmp_path)
    markup = text(outputs, "text/html")
    assert '<aside style=' in markup and "Inspect Guidance" in markup
    assert "display:flex;flex-wrap:wrap" in markup
    assert "data:image/png;base64," in markup
    conclusion = report.conclusion(report.load_report(tmp_path))
    for required in ("shared", "descriptive references", "not matched controls", "sample savings", "G-only"):
        assert required in conclusion or required == "shared" and "share one initialization" in conclusion


def test_live_recording_is_labeled_provisional_and_not_a_sealed_outcome(tmp_path):
    active = tmp_path / "units" / "trajectory-live"
    active.mkdir(parents=True)
    (active / "episode.mp4").write_bytes(b"media reference only")
    write(tmp_path / "progress.json", {"version": report.VERSION, "schema_version": 1,
        "status": "running", "active_unit": str(active), "active_progress": {"latest_episode": {
            "episode_id": "live-example", "n": 24, "success": False,
            "videos": [{"path": "episode.mp4"}]}}})
    snapshot = report.load_report(tmp_path)
    rendered = text(report.recording_outputs(snapshot, tmp_path), "text/html")
    assert "Provisional live recording" in rendered and "live-example" in rendered
    assert "episode.mp4" in rendered
    assert report.endpoint_rows(snapshot) == []


def test_live_selected_receipts_remain_visible_after_an_unrecorded_episode(tmp_path):
    active = tmp_path / "units" / "trajectory-live"
    media = active / "coaching_media"
    media.mkdir(parents=True)
    (media / "selected.mp4").write_bytes(b"video reference only")
    write(media / "selected.video.json", {"path": "coaching_media/selected.mp4",
          "episode_id": "earlier-steering-example", "checkpoint": 32, "selection": "outcome_gallery"})
    write(tmp_path / "progress.json", {"version": report.VERSION, "schema_version": 1,
        "status": "running", "active_unit": str(active), "active_progress": {"latest_episode": {
            "episode_id": "later-unrecorded", "n": 80, "success": False}}})
    snapshot = report.load_report(tmp_path)
    rendered = text(report.recording_outputs(snapshot, tmp_path), "text/html")
    assert "Provisional live recordings" in rendered and "earlier-steering-example" in rendered
    assert report.endpoint_rows(snapshot) == []


def test_collection_progress_uses_its_actual_capture_target(tmp_path):
    progress(tmp_path, stage="collection", active_progress={"n": 219, "total": 512})
    shown = text(report.progress_outputs(report.load_report(tmp_path)))
    assert "219 / 512" in shown and "219 / 1024" not in shown


def test_progress_distinguishes_fitting_and_feature_records_from_new_data(tmp_path):
    progress(tmp_path, stage="distillation", active_progress={"epoch": 60, "total": 120})
    shown = text(report.progress_outputs(report.load_report(tmp_path)))
    assert "Fitting epoch: 60 / 120" in shown and "Current acquisitions" not in shown
    progress(tmp_path, stage="distillation_features", active_progress={"n": 589, "total": 1000})
    shown = text(report.progress_outputs(report.load_report(tmp_path)))
    assert "Current unit records: 589 / 1000" in shown and "Current acquisitions" not in shown


def test_live_fitting_curve_is_provisional_and_not_a_sealed_initialization_result(tmp_path):
    progress(tmp_path, stage="distillation", active_progress={"epoch": 2, "total": 120,
        "curves": [{"epoch": i, "validation_original_kl": .1, "validation_new_kl": 2. - .1*i}
                   for i in range(3)]})
    snapshot = report.load_report(tmp_path)
    outputs = report._preview_outputs(snapshot)
    assert any("image/png" in o["data"] for o in outputs)
    assert "Ongoing fitting diagnostics" in text(outputs) and "Provisional" in text(outputs)
    assert report._initialization_outputs(snapshot) == []


def test_historical_reference_is_explicit_sealed_immutable_and_not_fresh(tmp_path):
    source = tmp_path / "history"
    source.mkdir()
    root = tmp_path / "current"
    root.mkdir()
    trajectory(source)
    path = source / "units" / "trajectory"
    value = json.loads((path / "summary.json").read_text())
    value["settings"]["phase"] = "confirmation"
    write(path / "summary.json", value)
    before = sealed_files(source)
    output = report.write_reference_context(root, [("Earlier FD+TD", path)])
    assert sealed_files(source) == before
    context = json.loads(output.read_text())
    assert len(context["rows"]) == 2 and context["sources"][0]["summary_sha256"] == hashlib.sha256(
        (path / "summary.json").read_bytes()).hexdigest()
    snapshot = report.load_report(root)
    assert not snapshot["complete"] and snapshot["completed_trajectories"] == 0
    assert report.endpoint_rows(snapshot) == []
    shown = text(report.result_outputs(snapshot))
    assert "Historical Unassisted Endpoints" in shown and "not matched controls" in shown
    old = output.read_bytes(), output.stat().st_mtime_ns
    report.write_reference_context(root, [("Earlier FD+TD", path)])
    assert old == (output.read_bytes(), output.stat().st_mtime_ns)
    with pytest.raises(report.ArtifactError, match="immutable"):
        report.write_reference_context(root, [("Changed label", path)])
    with pytest.raises(report.ArtifactError, match="completed unit"):
        report.write_reference_context(path, [("Earlier FD+TD", path)])
    (path / "COMPLETED").unlink()
    with pytest.raises(report.ArtifactError, match="sealed"):
        report.write_reference_context(root, [("Earlier FD+TD", path)])


def test_explicit_timing_reduction_uses_only_accepted_coached_decisions(tmp_path):
    path = unit(tmp_path, "collection", "collection", settings={"condition": "G"}, episodes=[])
    source = write(path / "coaching_media" / "episode.json", {"episode": {"coaching_windows": [
        {"enabled": True, "instructions": [{}], "assessable": True, "cue_to_execution_s": .8},
        {"enabled": False, "instructions": [], "assessable": True, "cue_to_execution_s": .7},
        {"enabled": True, "instructions": [{}], "assessable": False, "cue_to_execution_s": .9}]}})
    summary = json.loads((path / "summary.json").read_text())
    summary["episodes"] = [episode(8, media_source={"path": "coaching_media/episode.json",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})]
    write(path / "summary.json", summary)
    before = sealed_files(path)
    assert report.load_report(tmp_path)["guidance_timing"] == []
    outputs = report.write_guidance_timing(tmp_path)
    assert sealed_files(path) == before
    snapshot = report.load_report(tmp_path)
    row = snapshot["guidance_timing"][0]["rows"][0]
    assert row["delays_s"] == [.8] and row["decisions"] == 3 and row["enabled"] == 2
    old = outputs[0].read_bytes(), outputs[0].stat().st_mtime_ns
    report.write_guidance_timing(tmp_path)
    assert old == (outputs[0].read_bytes(), outputs[0].stat().st_mtime_ns)
    summary["episodes"][0]["n"] += 1
    write(path / "summary.json", summary)
    with pytest.raises(report.ArtifactError, match="source changed"):
        report.write_guidance_timing(tmp_path)


def test_completed_conclusion_reports_observed_endpoints_not_guided_success(tmp_path):
    trajectory(tmp_path, "first", seed=11)
    second = trajectory(tmp_path, "second", seed=12)
    progress(tmp_path, status="completed", completed_units=2, planned_units=2)
    shown = report.conclusion(report.load_report(tmp_path))
    assert "4 / 16" in shown and "13.5" in shown
    assert "Both streams ended with higher observed moderate-A mean return" in shown
    assert "G seed 11: 2/4 to 2/4" in shown
    assert "did not translate into a repeated-layout success gain" in shown
    assert "repeated common four" in shown and "not matched controls" in shown
    value = json.loads((second / "summary.json").read_text())
    for panel in value["evaluations"]:
        if panel["environment"] == "moderate_A" and panel["n"] == 1024:
            for ep in panel["episodes"][:4]:
                ep["task_return"] = -100.
    write(second / "summary.json", value)
    shown = report.conclusion(report.load_report(tmp_path))
    assert "consistent unassisted moderate-A return improvement was not demonstrated" in shown


def test_provisional_conclusion_identifies_unfinished_endpoint_after_acquisition(tmp_path):
    progress(tmp_path, status="budget_paused", active_progress={
        "n": 1032, "total": 1024,
        "evaluation_preview": [
            {"n": 1024, "environment": "initial_A", "episodes": 8, "success": .125, "raw_return": -5.5},
            {"n": 1024, "environment": "moderate_A", "episodes": 7, "success": 2 / 7, "raw_return": 8.6},
        ]})
    shown = report.conclusion(report.load_report(tmp_path))
    assert "1,032 acquired intervals" in shown
    assert "15/16 final test episodes are saved" in shown
    assert "not pooled with sealed results" in shown
    assert "Provisional / incomplete" in shown


def test_conclusion_separates_temporary_success_from_endpoint_gain(tmp_path):
    trajectory(tmp_path, "first", seed=11)
    second = trajectory(tmp_path, "second", seed=12)
    value = json.loads((second / "summary.json").read_text())
    for panel in value["evaluations"]:
        if panel["environment"] == "initial_A" and panel["n"] == 256:
            panel["episodes"][2]["success"] = True
    write(second / "summary.json", value)
    progress(tmp_path, status="completed", completed_units=2, planned_units=2)
    shown = report.conclusion(report.load_report(tmp_path))
    assert "temporarily reached 3/4 but ended at 2/4" in shown
    assert "that gain did not persist" in shown


def test_closeout_verifier_rejects_incomplete_campaign_without_runtime_work(tmp_path):
    with pytest.raises(report.ArtifactError, match="incomplete campaign"):
        report.verify_completed_artifacts(tmp_path)


def test_final_case_protocol_is_visible_without_changing_original_reserve(tmp_path):
    progress(tmp_path)
    original = write(tmp_path / "reporting/closing_reserve/protocol.json", {
        "version": "plan19-phase3-fix8-closing-reserve-v1",
        "absolute_ceiling_hours": 8., "closeout_reserve_hours": .25})
    saved = original.read_bytes()
    final = write(tmp_path / "reporting/final_case_finish/protocol.json", {
        "version": "plan19-phase3-fix8-final-case-v1", "absolute_ceiling_hours": 8.,
        "scientific_hard_stop_hours": 7.9, "closeout_reserve_hours": 8. - 7.9})
    snapshot = report.load_report(tmp_path)
    assert snapshot["closing_reserve"]["closeout_reserve_hours"] == .25
    assert snapshot["final_case_finish"]["scientific_hard_stop_hours"] == 7.9
    output = tmp_path / "report.ipynb"
    report.build_notebook(tmp_path, output)
    intro = next(c.source for c in nbformat.read(output, as_version=4).cells
                 if c.metadata.get(report._TAG) and c.id == "plan19-phase3-fix8-intro")
    assert "single remaining endpoint test" in intro
    assert original.read_bytes() == saved
    value = json.loads(final.read_text())
    value["absolute_ceiling_hours"] = 9.
    write(final, value)
    with pytest.raises(report.ArtifactError, match="final-case"):
        report.load_report(tmp_path)


def test_reused_baseline_recordings_resolve_to_original_completed_unit(tmp_path):
    origin = unit(tmp_path, "original-panel")
    (origin / "media").mkdir()
    (origin / "media/clip.mp4").write_bytes(b"saved video")
    write(origin / "media/clip.json", {})
    target = trajectory(tmp_path)
    summary = json.loads((target / "summary.json").read_text())
    for panel in summary["evaluations"]:
        if panel["n"] == 0:
            for ep in panel["episodes"]:
                ep.update(reused_from_unit=str(origin), videos=[{"path": "media/clip.mp4"}],
                          media_source={"path": "media/clip.json"})
    write(target / "summary.json", summary)
    shown = text(report.recording_outputs(report.load_report(tmp_path), tmp_path), "text/html")
    assert "original-panel/media/clip.mp4" in shown and "original-panel/media/clip.json" in shown
    assert "shared initialization assessment, reused by receipt" in shown
    (origin / "COMPLETED").unlink()
    with pytest.raises(report.ArtifactError, match="sealed unit"):
        report.recording_outputs(report.load_report(tmp_path), tmp_path)
