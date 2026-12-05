"""Bounded Fix 9 reporting acceptance using tiny CPU-only scalar artifacts."""

import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_spatial_student import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def unit(root, name, operation="software", sealed=True, **fields):
    path = root / "units" / name
    value = {"version": report.VERSION, "schema_version": 1, "operation": operation,
             "unit_path": str(path), "settings": fields.pop("settings", {}), **fields}
    write(path / "summary.json", value)
    if sealed:
        (path / "COMPLETED").touch()
    return path


def episode(seed, **fields):
    return {"seed": seed, "episode_id": f"ep-{seed}", "n": seed, "task_return": float(seed),
            "success": False, "videos": [], **fields}


def trajectory(root, index=0, **fields):
    panels = [{"environment": env, "n": n, "acquired_count": n + bool(n)*3,
               "episodes": [episode(i, task_return=i + (i+1)*n/1024, success=i < 2)
                            for i in range(8 if n in (0, 1024) else 4)]}
              for env in report.ENVIRONMENTS for n in (0, 256, 512, 768, 1024)]
    return unit(root, f"trajectory-{index}", "trajectory", settings={"condition": "G", "index": index,
                "seed": 100+index, "total": 1024}, n=1027, **{"evaluations": panels, **fields})


def shown(outputs, mime="text/plain"):
    return "\n".join(o["data"].get(mime, "") for o in outputs)


@pytest.fixture(autouse=True)
def isolated_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DEFAULT_NOTEBOOK", tmp_path / "absent.ipynb")


@pytest.fixture
def figures(monkeypatch):
    saved = []
    monkeypatch.setattr(report, "_figure", lambda figure, caption: saved.append(figure) or report._html("", caption))
    return saved


def test_import_is_runtime_independent():
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'pybullet', 'transformers', 'cv2'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_spatial_student import report
from numerical_experiment.picar_spatial_student import VERSION
assert report.VERSION == VERSION
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_missing_and_pending_are_read_only_and_never_open_full_states(tmp_path, monkeypatch, figures):
    root = tmp_path / "missing"
    assert report.load_report(root)["units"] == [] and not root.exists()
    path = unit(root, "unfinished", sealed=False)
    (path / "summary.json").write_text("unsealed summary must not be parsed")
    (path / "state.pt").write_bytes(b"never read")
    write(path / "progress.json", {"stage": "collect", "n": 27, "total": 1024})
    write(root / "progress.json", {"stage": "collection", "status": "paused", "charged_seconds": 3600,
        "completed_trajectories": 0, "max_hours": 14, "active_progress": {}, "forecast": {"remaining_hours": [10, 13]}})
    original, opened = report._prior._read, []

    def guarded(path, limit):
        opened.append(path.name)
        assert path.name == "progress.json"
        return original(path, limit)

    monkeypatch.setattr(report._prior, "_read", guarded)
    snapshot = report.load_report(root)
    assert snapshot["pending"] == ["unfinished"] and snapshot["units"] == []
    text = shown(report.progress_outputs(snapshot))
    assert "paused" in text and "Acquisitions: 27" in text and "10--13 h" in text
    assert "Provisional / incomplete" in text and "No sealed online-learning" in report.conclusion(snapshot)
    assert opened == ["progress.json", "progress.json"]


@pytest.mark.parametrize("kind", ["version", "nonfinite", "size", "symlink", "duplicate", "episodes"])
def test_invalid_or_unbounded_artifacts_fail_clearly(tmp_path, monkeypatch, kind):
    path = unit(tmp_path, "one")
    if kind == "version":
        value = json.loads((path / "summary.json").read_text())
        value["version"] = "wrong"
        write(path / "summary.json", value)
    elif kind == "nonfinite":
        (tmp_path / "progress.json").write_text('{"charged_seconds": NaN}')
    elif kind == "size":
        monkeypatch.setattr(report, "MAX_TOTAL_BYTES", 1)
    elif kind == "symlink":
        (tmp_path / "units" / "link").symlink_to(path, target_is_directory=True)
    elif kind == "episodes":
        value = json.loads((path / "summary.json").read_text())
        value["episodes"] = "invalid"
        write(path / "summary.json", value)
    else:
        trajectory(tmp_path)
        value = json.loads((tmp_path / "units/trajectory-0/summary.json").read_text())
        unit(tmp_path, "duplicate", **{k: v for k, v in value.items() if k not in ("unit_path", "version", "schema_version")})
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


def test_common_four_and_all_eight_are_distinct_and_layout_paired(tmp_path, figures):
    path = trajectory(tmp_path)
    value = json.loads((path / "summary.json").read_text())
    for panel in value["evaluations"]:
        if panel["n"] == 1024:
            panel["episodes"].reverse()
    write(path / "summary.json", value)
    snapshot = report.load_report(tmp_path)
    rows = report.evaluation_rows(snapshot)
    assert len(rows) == 10 and all(r["episodes"] == 4 for r in rows)
    last = next(r for r in rows if r["n"] == 1024)
    assert last["task_return"] == 4 and last["acquired_count"] == 1027
    endpoint = report.endpoint_rows(snapshot)[0]
    assert endpoint["Pre return"] == 3.5 and endpoint["Post return"] == 8
    assert endpoint["Paired change"] == 4.5
    assert endpoint["SE"] == pytest.approx(math.sqrt(6/8))
    assert endpoint["95% CI lower"] == pytest.approx(4.5-2.364624251*math.sqrt(6/8))
    text = shown(report.result_outputs(snapshot, tmp_path))
    assert "independence" in text and "not independent training replicas" in text
    learning = next(f for f in figures if any(a.get_title() == "initial A task return" for a in f.axes))
    assert len(learning.axes) == 4
    assert list(learning.axes[0].lines[0].get_ydata())[-1] == 4
    assert all(any(list(line.get_xdata()) == [768, 768] for line in axis.lines) for axis in learning.axes)


def test_signed_steering_supplement_enriches_only_matching_checkpoint(tmp_path, figures):
    unit(tmp_path, "fit", "distillation", settings={"hidden_size": 64},
         curves=[{"epoch": 3, "train_kl": 1., "validation_kl": 1.1}],
         candidates={"kl": {"epoch": 3, "value": 1.1}})
    path = tmp_path / "reporting/alignment/bias"
    write(path / "summary.json", {"version": report.VERSION, "schema_version": 1,
        "operation": "alignment_audit", "rows": [{
            "hidden_size": 64, "epoch": 3, "split": "validation", "group": "left",
            "steering_error_mean": -.25}]})
    (path / "COMPLETED").touch()
    output = shown(report._fitting_outputs(report.load_report(tmp_path)))
    assert "Mean steering error (rad)" in output and "-0.25" in output


def test_selection_episode_count_is_not_an_episode_payload(tmp_path, figures):
    path = unit(tmp_path, "selected", "selection", hidden_size=128, episodes=8,
                criterion="kl", epoch=120, mean_return=2.)
    snapshot = report.load_report(tmp_path)
    assert "Selected Initialization" in shown(report._fitting_outputs(snapshot))
    value = json.loads((path / "summary.json").read_text())
    value["episodes"] = -1
    write(path / "summary.json", value)
    with pytest.raises(report.ArtifactError, match="selection.episodes"):
        report.load_report(tmp_path)


def test_missing_pre_endpoint_never_invents_paired_effects(tmp_path):
    path = trajectory(tmp_path)
    value = json.loads((path / "summary.json").read_text())
    for panel in value["evaluations"]:
        if panel["n"] == 0:
            panel["episodes"] = panel["episodes"][:4]
    write(path / "summary.json", value)
    snapshot = report.load_report(tmp_path)
    assert report.endpoint_rows(snapshot) == []
    assert len(report.evaluation_rows(snapshot)) == 10


def test_progress_curve_budget_accepts_full_fit_but_rejects_oversized_files(tmp_path):
    curves = [{"epoch": e, **{f"validation_diagnostic_{k}": .123456789 for k in range(55)}} for e in range(241)]
    path = write(tmp_path / "progress.json", {"active_progress": {"epoch": 240, "curves": curves}})
    assert 256 * 1024 < path.stat().st_size < report.MAX_PROGRESS_BYTES
    assert report.load_report(tmp_path)["progress"]["active_progress"]["epoch"] == 240
    path.write_text(" " * (report.MAX_PROGRESS_BYTES + 1))
    with pytest.raises(report.ArtifactError, match="size bound"):
        report.load_report(tmp_path)


def test_streams_must_share_the_common_panel(tmp_path):
    trajectory(tmp_path)
    path = trajectory(tmp_path, index=1)
    value = json.loads((path / "summary.json").read_text())
    value["evaluations"][0]["episodes"][0]["seed"] = 99
    write(path / "summary.json", value)
    with pytest.raises(report.ArtifactError, match="same baseline"):
        report.load_report(tmp_path)


def test_completion_requires_two_streams_paired_panels_and_audit(tmp_path):
    write(tmp_path / "progress.json", {"status": "completed", "completed_trajectories": 2})
    trajectory(tmp_path)
    trajectory(tmp_path, index=1)
    assert not report.load_report(tmp_path)["complete"]
    unit(tmp_path, "audit", "audit")
    assert report.load_report(tmp_path)["complete"]
    unit(tmp_path, "unfinished", sealed=False)
    assert not report.load_report(tmp_path)["complete"]


def test_distillation_curves_candidates_and_selection(tmp_path, figures):
    for size in (64, 128):
        curves = [{"epoch": e, "train_kl": .4-e*.1, "validation_kl": .5-e*.1,
                   "validation_direction_balanced_rmse": .2-e*.05,
                   "validation_left_agreement": .2, "validation_right_agreement": .4,
                   "validation_straight_agreement": .6, "validation_guided_count": 3,
                   "validation_guided_kl": .1, "validation_unguided_count": 7,
                   "validation_unguided_kl": .2} for e in range(2)]
        unit(tmp_path, f"fit-{size}", "distillation", settings={"hidden_size": size}, hidden_size=size,
             curves=curves, candidates={"kl": {"epoch": 1, "value": .4}, "steering": {"epoch": 1, "value": .15}},
             clipping_fraction=.25, seconds=12.)
    unit(tmp_path, "selected", "selection", hidden_size=128, criterion="steering", reason="Development task return")
    text = shown(report._fitting_outputs(report.load_report(tmp_path)))
    assert "3 / 0.1" in text and "7 / 0.2" in text and "Hidden size: 128" in text
    assert "Criterion: steering" in text and "Clipping fraction: 0.25" in text
    assert [line.get_label() for line in figures[0].axes[0].lines] == ["S64 train", "S64 validation", "S128 train", "S128 validation"]
    assert len(figures[0].axes[2].lines) == len(figures[0].axes[3].lines) == 3


def test_resource_and_live_timings_are_separate_without_empty_columns(tmp_path):
    unit(tmp_path, "resource", "resource", rows=[{"resolution": "320x240", "feature_median_s": .1,
        "feature_p95_s": .2, "teacher_seconds": .3, "merged_tokens": 90, "peak_vram_gb": 8.,
        "device_used_gb": 8.5, "peak_reserved_gb": 9., "grid": {"processed_width": 336, "processed_height": 252}}],
        selected_resolution=[320, 240], model_load_seconds=12, head_profiles=[{"hidden_size": 64, "update_seconds": .4,
            "offline_fit_batch_seconds": .02, "offline_batch_size": 64, "offline_context_length": 4}])
    unit(tmp_path, "teacher", "teacher_diagnostic", live_timings={"camera_to_command_median_s": .75,
        "camera_to_command_p95_s": 1.5, "physical_intervals": 80, "policy_commands": 30,
        "fallback_actions": 50, "fallback_fraction": .625})
    text = shown(report.progress_outputs(report.load_report(tmp_path)))
    assert "feature_median_s: 0.1" in text and "camera_to_command_median_s: 0.75" in text
    assert "camera_to_command_p95_s: 1.5" in text and "fallback_fraction: 0.625" in text
    assert "processed_width: 336" in text and "processed_height: 252" in text
    assert "device_used_gb: 8.5" in text and "peak_reserved_gb: 9" in text
    assert "offline_fit_batch_seconds: 0.02" in text and "offline_context_length: 4" in text
    assert "deadline_miss_rate" not in text


def test_geometry_uses_aggregates_and_saved_cases_not_training(tmp_path, figures):
    rows = [{"difficulty": d, "bearing_quantiles_deg": [-20, -15, -10, 0, 10, 15, 20],
             "accepted": 1024, "rejected": 15, "clear_fraction": .6*(1-d),
             "all_straight_blocked_fraction": d, "barrier_mean_m": .1,
             "barrier_variance_m2": .3*(1-d)+.01} for d in (0, .5, 1)]
    cases = [{"environment": env, "layout": {"start": [.5, 0], "yaw": 0,
             "target": [3, .2], "obstacle": [1.575, .3]}, "trace": []}
             for env in ("initial_A", "mid_A", "final_A")]
    path = unit(tmp_path, "geometry", "geometry", layout={"rows": rows}, rows=cases,
        examples=[{"environment": env, "path": f"{env}.png"} for env in ("initial_A", "mid_A", "final_A")])
    for env in ("initial_A", "mid_A", "final_A"):
        (path / f"{env}.png").write_bytes(b"link only")
    text = shown(report.result_outputs(report.load_report(tmp_path), tmp_path))
    assert "Geometry Admission Audit" in text and "navigation claim" in text
    assert "Preselected Initial A / Mid A / Final A" in text
    assert "Geometric Controller Feasibility" in text
    assert len(figures[1].axes[0].lines) == 3


def test_gallery_reuses_captions_and_groups_without_opening_media(tmp_path):
    path = unit(tmp_path, "collection", "collection", episodes=[episode(i, corrective_example=i >= 4,
        cue_text="Steer left <now>", guidance_status="delivered", videos=[{"path": f"media/{i}.mp4"}]) for i in range(7)])
    (path / "media").mkdir()
    for i in range(7):
        (path / f"media/{i}.mp4").write_bytes(b"link only")
    outputs = report.recording_outputs(report.load_report(tmp_path), tmp_path)
    markup, text = shown(outputs, "text/html"), shown(outputs)
    assert "Teacher / initial / failure: 3 selected / 7 observed" in text
    assert "First Steering / Barrier Corrections: 3 selected" in text
    assert "<summary>Teacher</summary>" in markup and "&lt;now&gt;" in markup
    assert "Final means moderate A" not in markup and "Fix 9's blocking endpoint" in markup
    assert "3.mp4" not in markup and markup.count("4.mp4") == 1
    assert "execution-bound overlays" in markup and "<details>" in markup


def test_live_gallery_uses_tiny_preview_without_scanning_receipts(tmp_path, monkeypatch):
    path = unit(tmp_path, "active", "trajectory", sealed=False)
    (path / "latest.mp4").write_bytes(b"link only")
    write(tmp_path / "progress.json", {"active_unit": str(path), "active_progress": {
        "latest_episode": episode(2, videos=[{"path": "latest.mp4"}])}})
    snapshot = report.load_report(tmp_path)
    monkeypatch.setattr(report._prior, "_read", lambda *args: pytest.fail("must not open media or event receipts"))
    text = shown(report.recording_outputs(snapshot, tmp_path))
    assert "Provisional live recording" in text
    assert report.endpoint_rows(snapshot) == []


def test_notebook_refresh_preserves_history_and_never_mutates_campaign(tmp_path, figures):
    root, output = tmp_path / "run", tmp_path / "results.ipynb"
    book = nbformat.v4.new_notebook(metadata={"custom": "preserve"}, cells=[
        nbformat.v4.new_markdown_cell("# Historical theory", id="title"),
        nbformat.v4.new_code_cell("print('old')", execution_count=7,
            outputs=[nbformat.v4.new_output("stream", name="stdout", text="saved\n")],
            metadata={"plan19_phase3_fix8": True}, id="plan19-phase3-fix9-progress")])
    original = json.loads(nbformat.writes(book))
    original["cells"][1]["source"] = ["print(", "'old')"]
    base = write(root / "history.ipynb", original)
    unit(root, "software")
    before = {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
              for p in root.rglob("*") if p.is_file()}
    report.build_notebook(root, output, base_notebook=base)
    first = json.loads(output.read_text())
    note = dict(nbformat.v4.new_markdown_cell("User note", id="note"))
    first["cells"].append(note)
    write(output, first)
    report.build_notebook(root, output, base_notebook=base)
    updated = json.loads(output.read_text())
    assert [c for c in updated["cells"] if not c["metadata"].get(report._TAG)] == original["cells"]+[note]
    assert updated["metadata"] == original["metadata"]
    assert len(updated["cells"]) == len(original["cells"])+5
    assert len({c["id"] for c in updated["cells"]}) == len(updated["cells"])
    assert "Fix 9: Diverse Starts" in updated["cells"][-3]["source"]
    assert before == {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                      for p in root.rglob("*") if p.is_file()}
    nbformat.validate(copy.deepcopy(updated))
    with pytest.raises(report.ArtifactError, match="history"):
        report.build_notebook(root, base, base_notebook=base)
