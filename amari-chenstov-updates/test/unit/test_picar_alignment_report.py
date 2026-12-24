"""Fix10 reporting acceptance with tiny scalar JSON fixtures; no GPU or runtime."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_alignment_coverage import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def unit(root, name, operation="software", sealed=True, **fields):
    path = root / "units" / name
    write(path / "summary.json", {"version": "independent-producer-label", "schema_version": 1,
        "operation": operation, "settings": fields.pop("settings", {}), "unit_path": str(path),
        "active_seconds": 2., **fields})
    if sealed:
        (path / "COMPLETED").touch()
    return path


def episode(seed, **fields):
    return {"seed": seed, "episode_id": f"ep-{seed}", "n": seed, "task_return": float(seed),
            "success": False, "videos": [], **fields}


def trajectory(root, **fields):
    panels = [{"environment": env, "n": n, "acquired_count": n + bool(n)*3,
               "episodes": [episode(i, task_return=i + (i+1)*n/1024, success=i < 2)
                            for i in range(8 if n in (0, 1024) else 4)]}
              for env in report.ENVIRONMENTS for n in (0, 256, 512, 768, 1024)]
    for panel in panels:
        if panel["n"] == 1024:
            panel["episodes"].reverse()
    return unit(root, "trajectory", "trajectory", settings={"index": 0, "seed": 123},
                condition="G", n=1027, **{"evaluations": panels, **fields})


def fit(root, scale, **fields):
    curves = []
    for epoch in (0, 1, 2):
        row = {"epoch": epoch, "learning_rate": .0001, "exposures": epoch * scale * 9}
        for split, count in (("train", scale * 9), ("validation", 6)):
            row.update({split + "_kl": .8 - .1*epoch/scale, split + "_count": count,
                        split + "_steering_rmse": .2, split + "_steering_error_mean": -.01,
                        split + "_direction_balanced_rmse": .25})
            for group in ("left", "right", "straight", "guided", "unguided"):
                row.update({split + "_" + group + "_" + k: v for k, v in {
                    "count": 2, "agreement": .5, "kl": .3, "steering_rmse": .2,
                    "steering_error_mean": -.02}.items()})
        curves.append(row)
    return unit(root, f"fit-{scale}", "distillation", settings={"scale": scale},
        **{"train_count": scale * 9, "validation_count": 6, "curves": curves, "selected_epoch": 1,
           "selected_curve": curves[1], "candidates": {"kl": {"epoch": 1}, "steering": {"epoch": 2}},
           "train_episodes": scale * 3, "validation_episodes": 2, "exposures": scale * 18,
           "seconds": 3., "clipping_fraction": .2, **fields})


def shown(outputs, mime="text/plain"):
    return "\n".join(o["data"].get(mime, "") for o in outputs)


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DEFAULT_NOTEBOOK", tmp_path / "absent.ipynb")


@pytest.fixture
def figures(monkeypatch):
    saved = []
    monkeypatch.setattr(report, "_figure", lambda figure, caption: saved.append(figure) or report._html("", caption))
    return saved


def test_import_never_loads_runtime_or_training_modules():
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'pybullet', 'transformers', 'cv2'}:
            raise AssertionError(fullname)
        if fullname.startswith('numerical_experiment.picar_alignment_coverage.') and fullname.rsplit('.', 1)[1] != 'report':
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_alignment_coverage import report
assert report._TAG == 'plan19_phase3_fix10'
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_partial_collection_exposes_saved_clips_without_sealed_metrics(tmp_path):
    root = tmp_path/"root"
    path = root/"units"/"collection-abc"
    write(root/"progress.json", {"schema_version": 1, "status": "running", "stage": "collection"})
    write(path/"progress.json", {"n": 20, "episodes": 1})
    receipt = {"success": False, "episode_id": "collect:1:0", "checkpoint": 0,
        "difficulty_start": 0., "path": "coaching_media/clip.mp4", "selection": "preselected"}
    write(path/"coaching_media"/"clip.video.json", receipt)
    (path/"coaching_media"/"clip.mp4").touch()
    snapshot = report.load_report(root)
    assert not snapshot["units"]
    assert len(snapshot["provisional_media"]) == 1
    text = shown(report.recording_outputs(snapshot, tmp_path), "text/html")
    assert "clip.mp4" in text
    assert "available provisional clips" in text
    assert "provisional recording from incomplete unit" in text
    assert not report.endpoint_rows(snapshot)


def test_before_first_unit_and_pending_work_are_read_only(tmp_path, figures):
    root = tmp_path / "missing"
    snapshot = report.load_report(root)
    assert snapshot["units"] == [] and not root.exists()
    assert "Not started" in shown(report.progress_outputs(snapshot))
    assert "Provisional / incomplete" in report.conclusion(snapshot)
    path = unit(root, "partial", sealed=False)
    (path / "summary.json").write_text("never parse unsealed results")
    write(path / "progress.json", {"stage": "features", "n": 7, "total": 40})
    write(root / "progress.json", {"status": "paused", "charged_seconds": 3600,
        "max_hours": 18, "active_progress": {}, "forecast": {"remaining_hours": [8., 14.]}})
    snapshot = report.load_report(root)
    assert snapshot["pending"] == ["partial"] and snapshot["units"] == []
    text = shown(report.progress_outputs(snapshot))
    assert "paused" in text and "8--14 h" in text and "n: 7" in text and "0 / 1" in text
    assert "alignment evidence" in shown(report.result_outputs(snapshot))
    assert len(figures) == 1  # Declared curriculum only, no empty fitting plots.


def test_actual_features_count_resource_and_selection_schemas(tmp_path, figures):
    unit(tmp_path, "raw", "features_raw", episodes=4, unique_histories=42, train_count=36,
         validation_count=6, action_counts={str(i): i+1 for i in range(8)}, tensors_bytes=4096)
    unit(tmp_path, "resource", "resource", feature_median_s=.3, offline_fit_batch_seconds=.1,
         fitted_parameters=12345, online_ltm=1800, online_stm=200, ewc_rank=64,
         update_seconds=.4, device_used_gb=8., context_response_norm=.2, prompt_input_parity=True)
    unit(tmp_path, "selection", "selection", scale=4, episodes=8, epoch=1)
    snapshot = report.load_report(tmp_path)
    text = shown(report.progress_outputs(snapshot) + report.result_outputs(snapshot))
    for expected in ("Episodes: 4", "Usable unique histories: 42", "Raw intervals", "reverse",
                     "camera forward", "fitted_parameters: 12345", "prompt_input_parity: True", "update_seconds: 0.4"):
        assert expected in text


def test_forecast_review_replaces_stale_pilot_without_mutating_run_progress(tmp_path):
    path = write(tmp_path / "progress.json", {"stage": "collection", "status": "running",
        "charged_seconds": 37280.46, "forecast": {"remaining_hours": [8., 14.]}})
    before = path.read_bytes()
    review = {"schema_version": 1, "version": "review-v1", "reviewed_on": "2026-12-03",
        "charged_hours": 10.36, "remaining_hours": [11., 18.], "projected_total_hours": [21., 29.],
        "stages": [{"stage": "Collection", "additional_hours": "4.5--7", "basis": "Recent usable-history rate"}],
        "qualification": "The existing cap has not been raised.",
        "repair_scenario": "A faster scenario is conditional, not measured."}
    source = write(tmp_path / "reporting" / "forecast-review-v1.json", review)
    text = shown(report.progress_outputs(report.load_report(tmp_path)))
    assert "11--18 h, reviewed at 10.36 charged h" in text
    assert "Forecast Review: 2026-12-03" in text and "projected total 21--29" in text
    assert path.read_bytes() == before
    review["remaining_hours"] = [18., 11.]
    write(source, review)
    with pytest.raises(report.ArtifactError, match="forecast range"):
        report.load_report(tmp_path)


def test_authorized_operational_budget_is_visible_without_changing_original_config(tmp_path):
    write(tmp_path / "progress.json", {"stage": "collection", "max_hours": 18., "charged_seconds": 37280.46})
    config = write(tmp_path / "orchestration/config.json", {"protocol": {"max_hours": 18.}})
    before = config.read_bytes()
    budget = {"schema_version": 1, "version": "budget-v1", "approved_on": "2026-12-03",
        "absolute_ceiling_hours": 30., "scientific_hard_stop_hours": 29.25,
        "preparation_hard_stop_hours": 25.75, "protected_online_hours": 3.5, "closeout_reserve_hours": .75}
    path = write(tmp_path / "reporting/budget-extension-v1/protocol.json", budget)
    text = shown(report.progress_outputs(report.load_report(tmp_path)))
    assert "Ceiling (h): 30" in text and "Preparation guard: 25.75" in text
    assert "performance repair is deferred" in text
    assert config.read_bytes() == before
    budget["closeout_reserve_hours"] = 1.
    write(path, budget)
    with pytest.raises(report.ArtifactError, match="reserves"):
        report.load_report(tmp_path)


def test_new_budget_supersedes_prior_receipt_without_mutating_it(tmp_path):
    budget = {"schema_version": 1, "version": "budget-v1", "approved_on": "2026-12-03",
        "absolute_ceiling_hours": 30., "scientific_hard_stop_hours": 29.25,
        "preparation_hard_stop_hours": 25.75, "protected_online_hours": 3.5, "closeout_reserve_hours": .75}
    old = write(tmp_path / "reporting/budget-extension-v1/protocol.json", budget)
    original = old.read_bytes()
    new = {**budget, "version": "budget-v2", "approved_on": "2026-12-04",
        "absolute_ceiling_hours": 33., "scientific_hard_stop_hours": 32.25,
        "preparation_hard_stop_hours": 28.75}
    path = write(tmp_path / "reporting/budget-extension-v2/protocol.json", new)
    text = shown(report.progress_outputs(report.load_report(tmp_path)))
    assert "Ceiling (h): 33" in text and "Preparation guard: 28.75" in text
    assert old.read_bytes() == original
    new["closeout_reserve_hours"] = 1.
    write(path, new)
    with pytest.raises(report.ArtifactError, match="reserves"):
        report.load_report(tmp_path)


def test_operational_budget_cannot_regress_to_an_older_ceiling(tmp_path):
    budget = {"schema_version": 1, "version": "budget-v1", "approved_on": "2026-12-03",
        "absolute_ceiling_hours": 30., "scientific_hard_stop_hours": 29.25,
        "preparation_hard_stop_hours": 25.75, "protected_online_hours": 3.5, "closeout_reserve_hours": .75}
    write(tmp_path / "reporting/budget-extension-v1/protocol.json", budget)
    write(tmp_path / "reporting/budget-extension-v2/protocol.json",
          {**budget, "absolute_ceiling_hours": 29., "scientific_hard_stop_hours": 28.25,
           "preparation_hard_stop_hours": 24.75})
    with pytest.raises(report.ArtifactError, match="decreases"):
        report.load_report(tmp_path)


def test_allocation_stop_shows_current_reason_not_historical_error(tmp_path):
    write(tmp_path / "progress.json", {"status": "allocation_limited",
        "message": "preparation allowance reached; online time protected",
        "error": "obsolete summary-size error"})
    text = shown(report.progress_outputs(report.load_report(tmp_path)))
    assert "preparation allowance reached" in text and "obsolete summary-size error" not in text
    write(tmp_path / "progress.json", {"status": "failed", "message": "old pause",
        "error": "current numerical failure"})
    text = shown(report.progress_outputs(report.load_report(tmp_path)))
    assert "current numerical failure" in text and "old pause" not in text


def test_nested_curves_use_actual_histories_and_selected_epoch(tmp_path, figures):
    for scale in (1, 2, 4):
        fit(tmp_path, scale)
    snapshot = report.load_report(tmp_path)
    text = shown(report._fitting_outputs(snapshot))
    assert "Fitting exposures: 72" in text and "Selected epoch: 1" in text
    assert "Bias (rad): -0.02" in text and "Group: guided" in text and "Count: 2" in text
    assert list(figures[0].axes[0].lines[0].get_xdata()) == [9, 18, 36]
    assert list(figures[0].axes[0].lines[0].get_ydata()) == pytest.approx([.7, .75, .775])
    assert len(figures[0].axes[1].lines) == 6
    assert "9 training histories" in report.conclusion(snapshot)


def test_provisional_fit_is_not_connected_to_sealed_data_size_curve(tmp_path, figures):
    fit(tmp_path, 1)
    write(tmp_path / "progress.json", {"active_progress": {"epoch": 2, "train_count": 18,
        "curves": [{"epoch": 1, "train_kl": .8, "validation_kl": .9}]}})
    snapshot = report.load_report(tmp_path)
    assert "Provisional fit only" in shown(report.progress_outputs(snapshot))
    assert all(line.get_linestyle() == "--" for line in figures[0].axes[0].lines)
    report._fitting_outputs(snapshot)
    assert list(figures[1].axes[0].lines[0].get_xdata()) == [9]


def test_matching_child_restores_curves_omitted_from_campaign_heartbeat(tmp_path, figures):
    child = tmp_path / "units" / "distillation-abc"
    write(child / "progress.json", {"stage": "distillation", "epoch": 1,
        "train_count": 18, "curves": [{"epoch": 1, "train_kl": .8, "validation_kl": .9}]})
    write(tmp_path / "progress.json", {"active_unit": str(child),
        "active_progress": {"stage": "distillation", "epoch": 2, "train_count": 18}})
    snapshot = report.load_report(tmp_path)
    active = report._active(snapshot)
    assert active["epoch"] == 2
    assert active["curves"][0]["epoch"] == 1
    assert "Provisional fit only" in shown(report.progress_outputs(snapshot))
    assert len(figures) == 1
    assert not snapshot["units"] and not report.endpoint_rows(snapshot)


@pytest.mark.parametrize("active_progress", [{}, {"stage": "collection", "n": 20}])
def test_unrelated_incomplete_child_never_supplies_active_fit_curves(tmp_path, active_progress):
    write(tmp_path / "units" / "distillation-old" / "progress.json", {
        "curves": [{"epoch": 1, "train_kl": .8, "validation_kl": .9}]})
    write(tmp_path / "progress.json", {"active_unit": str(tmp_path / "units" / "collection-new"),
        "active_progress": active_progress})
    assert report._active(report.load_report(tmp_path)) == active_progress


def test_single_G_common_four_and_paired_eight_remain_distinct(tmp_path, figures):
    trajectory(tmp_path)
    snapshot = report.load_report(tmp_path)
    rows, endpoints = report.evaluation_rows(snapshot), report.endpoint_rows(snapshot)
    assert len(rows) == 10 and all(r["episodes"] == 4 and r["Stream"] == "G" for r in rows)
    endpoint = next(r for r in rows if r["n"] == 1024)
    assert endpoint["task_return"] == 4 and endpoint["acquired_count"] == 1027
    assert endpoints[0]["Pre return"] == 3.5 and endpoints[0]["Post return"] == 8
    assert endpoints[0]["Paired change"] == 4.5
    assert endpoints[0]["SE"] == pytest.approx((6/8)**.5)
    assert "one trained agent" in shown(report._learning_outputs(snapshot))
    assert list(figures[0].axes[0].lines[0].get_ydata())[-1] == 4
    write(tmp_path / "progress.json", {"status": "completed", "completed_trajectories": 1})
    assert not report.load_report(tmp_path)["complete"]
    unit(tmp_path, "audit", "final_audit")
    assert report.load_report(tmp_path)["complete"]


def test_missing_layouts_do_not_fabricate_paired_endpoints(tmp_path):
    path = trajectory(tmp_path)
    value = json.loads((path / "summary.json").read_text())
    for panel in value["evaluations"]:
        if panel["n"] == 0:
            panel["episodes"] = panel["episodes"][:4]
    write(path / "summary.json", value)
    snapshot = report.load_report(tmp_path)
    assert report.endpoint_rows(snapshot) == []
    assert len(report.evaluation_rows(snapshot)) == 10


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e999", '"not numeric"'])
def test_nonfinite_or_malformed_scalar_fails(tmp_path, bad):
    (tmp_path / "progress.json").write_text('{"charged_seconds": ' + bad + '}')
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


@pytest.mark.parametrize("kind", ["schema", "size", "symlink", "count", "curve", "duplicate"])
def test_bad_summaries_fail_clearly(tmp_path, monkeypatch, kind):
    path = fit(tmp_path, 1)
    value = json.loads((path / "summary.json").read_text())
    if kind == "schema":
        value["schema_version"] = 2
    elif kind == "size":
        monkeypatch.setattr(report, "MAX_TOTAL_BYTES", 1)
    elif kind == "symlink":
        (tmp_path / "units/link").symlink_to(path, target_is_directory=True)
    elif kind == "count":
        value["train_count"] = -1
    elif kind == "curve":
        value["curves"][0]["train_kl"] = "bad"
    else:
        trajectory(tmp_path)
        unit(tmp_path, "duplicate", "trajectory", settings={"condition": "G", "index": 0}, n=10)
    write(path / "summary.json", value)
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


def test_collection_has_separate_byte_and_complexity_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "MAX_JSON_BYTES", 1024)
    monkeypatch.setattr(report, "MAX_COLLECTION_BYTES", 8192)
    monkeypatch.setattr(report, "MAX_JSON_NODES", 40)
    monkeypatch.setattr(report, "MAX_COLLECTION_NODES", 200)
    path = unit(tmp_path, "collection-abc", "collection", episodes=[episode(1,
        coaching_events=[{"note": "x" * 100} for _ in range(50)])])
    saved = hashlib.sha256((path / "summary.json").read_bytes()).hexdigest()
    snapshot = report.load_report(tmp_path)
    assert len(snapshot["units"][0]["summary"]["episodes"]) == 1
    assert hashlib.sha256((path / "summary.json").read_bytes()).hexdigest() == saved


@pytest.mark.parametrize("kind", ["ordinary_bytes", "collection_bytes", "progress_bytes",
                                  "ordinary_nodes", "collection_nodes", "progress_nodes", "aggregate"])
def test_collection_exception_preserves_other_resource_bounds(tmp_path, monkeypatch, kind):
    operation = "collection" if kind.startswith("collection") else "software"
    path = unit(tmp_path, operation + "-abc", operation, notes="x" * 512,
                rows=[{"value": 1} for _ in range(30)])
    if kind == "ordinary_bytes":
        monkeypatch.setattr(report, "MAX_JSON_BYTES", 512)
    elif kind == "collection_bytes":
        monkeypatch.setattr(report, "MAX_COLLECTION_BYTES", 512)
    elif kind == "progress_bytes":
        write(tmp_path / "progress.json", {"notes": "x" * 512})
        monkeypatch.setattr(report, "MAX_PROGRESS_BYTES", 128)
    elif kind == "ordinary_nodes":
        monkeypatch.setattr(report, "MAX_JSON_NODES", 30)
    elif kind == "collection_nodes":
        monkeypatch.setattr(report, "MAX_COLLECTION_NODES", 30)
    elif kind == "progress_nodes":
        write(tmp_path / "progress.json", {"notes": list(range(40))})
        monkeypatch.setattr(report, "MAX_JSON_NODES", 30)
    else:
        monkeypatch.setattr(report, "MAX_TOTAL_BYTES", 512)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)


def test_large_collection_stays_concise_in_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "MAX_JSON_BYTES", 1024)
    monkeypatch.setattr(report, "MAX_COLLECTION_BYTES", 64 * 1024)
    marker = "FULL_EPISODE_PAYLOAD_MUST_NOT_APPEAR"
    path = unit(tmp_path / "run", "collection-abc", "collection",
        records=20, episodes=[episode(i, coaching_events=[{"note": marker * 100}]) for i in range(3)])
    original = (path / "summary.json").read_bytes()
    output = tmp_path / "report.ipynb"
    report.build_notebook(tmp_path / "run", output)
    assert marker not in output.read_text()
    assert "Initialization Data" in output.read_text()
    assert (path / "summary.json").read_bytes() == original


@pytest.mark.parametrize("bad", ["nonfinite", "depth", "array", "operation"])
def test_collection_allowance_still_validates_json_and_schema(tmp_path, monkeypatch, bad):
    path = unit(tmp_path, "collection-abc", "collection")
    value = json.loads((path / "summary.json").read_text())
    if bad == "nonfinite":
        value["notes"] = float("inf")
        (path / "summary.json").write_text(json.dumps(value))
    else:
        if bad == "depth":
            nested = 0
            for _ in range(26):
                nested = [nested]
            value["notes"] = nested
        elif bad == "array":
            monkeypatch.setattr(report._prior, "MAX_ROWS", 16)
            value["notes"] = list(range(17))
        else:
            value["operation"] = "software"
        write(path / "summary.json", value)
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


def test_gallery_bounded_order_escaping_and_no_payload_reads(tmp_path, monkeypatch):
    path = unit(tmp_path, "collection", "collection", episodes=[episode(i, preselected=i == 5,
        corrective_example=i == 4, cue_text="steer left <now>", guidance_status="delivered",
        videos=[{"path": f"{i}.mp4"}]) for i in range(7)])
    for i in range(7):
        (path / f"{i}.mp4").write_bytes(b"link only; never open")
    (path / "state.pt").write_bytes(b"never read")
    original = Path.open

    def guard(file, *args, **kwargs):
        assert file.name in {"summary.json", "progress.json"}
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    snapshot = report.load_report(tmp_path)
    output = report.recording_outputs(snapshot, tmp_path)
    markup, text = shown(output, "text/html"), shown(output)
    assert "teacher initialization / initial / failure: 3 clips / 7 observed" in text
    assert "<summary>medium</summary>" not in markup and "<summary>final</summary>" not in markup
    assert "&lt;now&gt;" in markup and "<now>" not in markup
    assert "3.mp4" not in markup and "5.mp4" in markup and "4.mp4" in markup


def test_notebook_refresh_appends_own_section_and_preserves_history_verbatim(tmp_path):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    book = nbformat.v4.new_notebook(metadata={"custom": {"keep": 1}}, cells=[
        nbformat.v4.new_markdown_cell("# Historical Fix9 partial outcome", id="title"),
        nbformat.v4.new_code_cell("print('past')", id="plan19-phase3-fix10-progress", execution_count=19,
            metadata={"plan19_phase3_fix9": True}, outputs=[nbformat.v4.new_output("stream", name="stdout", text="past\n")])])
    original = json.loads(nbformat.writes(book))
    original["cells"][1]["source"] = ["print(", "'past')"]
    base = write(root / "history.ipynb", original)
    saved = hashlib.sha256(base.read_bytes()).hexdigest()
    report.build_notebook(root, output, base_notebook=base)
    first = json.loads(output.read_text())
    assert first["cells"][:2] == original["cells"]
    assert "Phase 3 Fix 10: Student Alignment" in first["cells"][2]["source"]
    assert first["cells"][3]["id"].endswith("-new")
    assert all(c["metadata"].get(report._TAG) for c in first["cells"][2:])
    assert "display_progress" in first["cells"][3]["source"]
    note = dict(nbformat.v4.new_markdown_cell("User note", id="user-note"))
    first["cells"].append(note)
    write(output, first)
    write(root / "progress.json", {"charged_seconds": 7200})
    report.build_notebook(root, output, base_notebook=base)
    updated = json.loads(output.read_text())
    assert [c for c in updated["cells"] if not c["metadata"].get(report._TAG)] == original["cells"] + [note]
    assert updated["metadata"] == original["metadata"] and len(updated["cells"]) == len(first["cells"])
    progress = next(c for c in updated["cells"] if c.get("metadata", {}).get(report._TAG)
                    and "display_progress" in c.get("source", ""))
    assert "Charged hours: 2" in shown(progress["outputs"])
    assert hashlib.sha256(base.read_bytes()).hexdigest() == saved
    nbformat.validate(copy.deepcopy(updated))


def test_refresh_keeps_fix10_before_later_sections_and_exposes_recordings(tmp_path, figures):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    report.build_notebook(root, output)
    book = json.loads(output.read_text())
    later = dict(nbformat.v4.new_markdown_cell("### Fix11", id="later-section"))
    book["cells"].append(later)
    write(output, book)
    report.build_notebook(root, output)
    refreshed = json.loads(output.read_text())
    assert refreshed["cells"][-1] == later
    assert "Design In Brief" in refreshed["cells"][0]["source"]
    results = next(c for c in refreshed["cells"] if c.get("metadata", {}).get(report._TAG)
                   and "display_results" in c.get("source", ""))
    assert results["outputs"][0]["data"]["text/html"].startswith("<h4>Recordings</h4>")


def test_base_snapshot_and_completed_artifacts_cannot_be_overwritten(tmp_path):
    root = tmp_path / "run"
    base = write(root / "history.ipynb", dict(nbformat.v4.new_notebook()))
    with pytest.raises(report.ArtifactError, match="history"):
        report.build_notebook(root, base)
    path = unit(root, "sealed")
    with pytest.raises(report.ArtifactError, match="immutable"):
        report.build_notebook(root, path / "report.ipynb")
