"""Artifact-only Fix11 acceptance using scalar fixtures, never experiment code."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_stm_shape import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return path


def seal(path):
    data = (path / "summary.json").read_bytes()
    manifest = write(path / "manifest.json", {"status": "completed", "final_files": {
        "summary.json": {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)},
        "metrics.csv": {"sha256": "not-read-by-report", "bytes": 10}}})
    write(path / "COMPLETED", {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})


def unit(root, name, operation="software", sealed=True, **fields):
    path = root / "units" / name
    write(path / "summary.json", {"version": "independent-producer", "schema_version": 1,
        "operation": operation, "unit_path": str(path), "settings": fields.pop("settings", {}),
        "active_seconds": 2., **fields})
    if sealed:
        seal(path)
    return path


def episode(seed, **fields):
    return {"seed": seed, "episode_id": f"ep-{seed}", "task_return": float(seed),
            "success": False, "videos": [], **fields}


def panels(offset=0., actual=None):
    actual = actual or [0, 260, 520, 780, 1040]
    return [{"environment": env, "n": n, "acquired_count": acquired,
             "episodes": [episode(i, task_return=i + acquired / 1024 + (offset if n else 0))
                          for i in range(8 if n in (0, 1024) else 4)]}
            for env in report.ENVIRONMENTS for n, acquired in zip(report.CHECKPOINTS, actual)]


def trajectory(root, condition="R", phase="development", replica=0, shape=None, offset=0., **fields):
    shape = shape or ("A1" if condition == "F-off" else condition)
    recipe = {"fd_strength": 0. if condition in ("R", "F-off") else 12., "ridge": .1}
    settings = {"condition": condition, "shape": shape, "phase": phase,
                "replica": replica, "seed": 100 + replica + (10 if phase == "assessment" else 0), "recipe": recipe}
    name = fields.pop("name", f"trajectory-{phase}-{replica}-{condition}")
    return unit(root, name, "trajectory", **{"settings": settings, "n": 1040,
        "evaluations": panels(offset), "active_seconds": 100. if condition == "R" else 150., **fields})


def update(path, change):
    value = json.loads((path / "summary.json").read_text())
    change(value)
    write(path / "summary.json", value)
    seal(path)


def complete(root, replicas=2):
    unit(root, "selection-1", "selection", selected_shape="A1", selected_recipe={"fd_strength": 12.},
         assessment_replicas=replicas, candidates=[])
    for condition in report.STM_PARAMETERS:
        trajectory(root, condition)
    for replica in range(replicas):
        for condition in ("R", "A1", "F-off"):
            trajectory(root, condition, "assessment", replica)
    unit(root, "final_audit-1", "final_audit", passed=True)
    write(root / "progress.json", {"status": "completed", "stage": "done", "charged_seconds": 7200.,
        "max_hours": 24, "completed_units": 7 + 3 * replicas, "completed_trajectories": 5 + 3 * replicas,
        "planned_trajectories": 5 + 3 * replicas})


def shown(outputs, mime="text/plain"):
    return "\n".join(o["data"].get(mime, "") for o in outputs)


@pytest.fixture
def figures(monkeypatch):
    saved = []
    monkeypatch.setattr(report, "_figure", lambda fig, caption: saved.append(fig) or report._html("", caption))
    return saved


def test_import_and_missing_root_never_load_runtime_or_numerical_modules(tmp_path):
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'pybullet', 'transformers', 'cv2', 'numpy'}:
            raise AssertionError(fullname)
        if fullname.startswith('numerical_experiment.picar_stm_shape.') and fullname.rsplit('.', 1)[1] != 'report':
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_stm_shape import report
assert report._TAG == 'plan19_phase3_fix11'
assert report.load_report(sys.argv[1])['complete'] is False
assert 'torch' not in sys.modules
"""
    root = tmp_path / "absent"
    subprocess.run([sys.executable, "-c", code, str(root)], check=True, capture_output=True, text=True)
    assert not root.exists()


def test_partial_is_read_only_and_live_progress_is_not_scientific_evidence(tmp_path, figures):
    root = tmp_path / "run"
    path = trajectory(root, sealed=False)
    # An unfinished/malformed summary must never be opened.
    (path / "summary.json").write_text("not scientific evidence")
    write(path / "progress.json", {"n": 512, "condition": "H1"})
    write(root / "progress.json", {"status": "running", "stage": "development", "charged_seconds": 3600,
        "completed_units": 0, "completed_trajectories": 0, "planned_trajectories": 11,
        "max_hours": 24, "active_progress": {"n": 513, "condition": "H1"},
        "forecast": {"remaining_hours": [18, 21]}, "decisions": ["Provisional recipes frozen"],
        "updated_at": "2026-12-05T12:00:00Z"})
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    snapshot = report.load_report(root)
    assert snapshot["units"] == [] and snapshot["pending"] == [path.name]
    assert report.area_rows(snapshot) == report.endpoint_rows(snapshot) == []
    status = shown(report.progress_outputs(snapshot))
    assert "0 / 11" in status and "Acquisitions: 513" in status and "Charged hours: 1" in status
    assert "Ceiling (h): 24" in status and "2026-12-05T12:00:00Z" in status and "18--21 h" in status
    assert "Provisional recipes frozen" in status
    assert "pending" in shown(report.result_outputs(snapshot)).lower()
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("replicas", [1, 2])
def test_complete_requires_full_scope_selection_audit_and_panel_denominators(tmp_path, replicas):
    complete(tmp_path, replicas)
    snapshot = report.load_report(tmp_path)
    assert snapshot["complete"] and snapshot["completed_trajectories"] == 5 + 3 * replicas
    audit = tmp_path / "units/final_audit-1"
    update(audit, lambda value: value.update(passed=False))
    assert not report.load_report(tmp_path)["complete"]
    update(audit, lambda value: value.update(passed=True))
    endpoint = tmp_path / "units/trajectory-assessment-0-A1"
    update(endpoint, lambda value: value["evaluations"][4].update(episodes=value["evaluations"][4]["episodes"][:4]))
    assert not report.load_report(tmp_path)["complete"]


def test_common_four_and_eight_paired_endpoints_never_mix(tmp_path, figures):
    path = trajectory(tmp_path)
    update(path, lambda value: [panel["episodes"].reverse() for panel in value["evaluations"] if panel["n"] == 1024])
    snapshot = report.load_report(tmp_path)
    rows, endpoints = report.evaluation_rows(snapshot), report.endpoint_rows(snapshot)
    assert len(rows) == 10 and all(r["episodes"] == 4 for r in rows)
    endpoint = next(r for r in rows if r["n"] == 1024)
    assert endpoint["task_return"] == pytest.approx(1.5 + 1040 / 1024)
    assert endpoint["acquired_count"] == 1040
    assert endpoints[0]["Post return"] == pytest.approx(3.5 + 1040 / 1024)
    assert endpoints[0]["Pairs"] == 8 and endpoints[0]["Paired change"] == pytest.approx(1040 / 1024)
    report._learning_outputs(snapshot)
    assert len(figures[0].axes) == 2
    assert list(figures[0].axes[0].lines[0].get_xdata()) == [0, 260, 520, 780, 1040]
    assert list(figures[0].axes[0].lines[0].get_ydata())[-1] == pytest.approx(endpoint["task_return"])


def test_layout_paired_ci_uses_differences_not_pooled_episodes(tmp_path):
    path = trajectory(tmp_path)
    def change(value):
        for panel in value["evaluations"]:
            if panel["n"] == 1024:
                for e in panel["episodes"]:
                    e["task_return"] = 2 * e["seed"] + 1
    update(path, change)
    row = report.endpoint_rows(report.load_report(tmp_path))[0]
    assert row["Paired change"] == 4.5
    assert row["SE"] == pytest.approx((6 / 8)**.5)
    assert row["95% CI lower"] == pytest.approx(4.5 - 2.364624251 * (6 / 8)**.5)


def test_shared_baseline_units_and_initial_evaluations_are_not_extra_trajectories(tmp_path):
    initial = [p for p in panels() if p["n"] == 0]
    unit(tmp_path, "baseline-development0", "baseline", settings={"phase": "development", "replica": 0},
         evaluations=initial, active_seconds=50.)
    path = trajectory(tmp_path)
    update(path, lambda value: value.update(initial_evaluations=initial,
        evaluations=[p for p in value["evaluations"] if p["n"] != 0]))
    snapshot = report.load_report(tmp_path)
    assert snapshot["completed_trajectories"] == 1 and len(report.evaluation_rows(snapshot)) == 10
    assert all(r["Online seconds"] == 100 for r in report.area_rows(snapshot))
    assert "baseline-development0" in shown(report._cost_outputs(snapshot))
    # Exact copies may appear in both fields, but not twice within one field.
    update(path, lambda value: value["evaluations"].extend(initial))
    assert len(report.evaluation_rows(report.load_report(tmp_path))) == 10
    update(path, lambda value: value["evaluations"].append(initial[0]))
    with pytest.raises(report.ArtifactError, match="duplicate"):
        report.load_report(tmp_path)


def test_panel_index_defines_common_four_even_when_baseline_and_endpoint_are_reordered(tmp_path):
    path = trajectory(tmp_path)
    def change(value):
        for panel in value["evaluations"]:
            for i, e in enumerate(panel["episodes"]):
                e["panel_index"] = i
            panel["episodes"].reverse()
    update(path, change)
    rows = report.evaluation_rows(report.load_report(tmp_path))
    assert rows[0]["task_return"] == 1.5
    assert rows[4]["task_return"] == pytest.approx(1.5 + 1040 / 1024)
    update(path, lambda value: value["evaluations"][0]["episodes"][0].update(panel_index=0))
    with pytest.raises(report.ArtifactError, match="panel_index"):
        report.load_report(tmp_path)


def test_raw_resource_lists_render_as_six_compact_scalar_rows(tmp_path):
    unit(tmp_path, "calibration-1", "calibration",
         recipes={s: {"fd_strength": 0 if s == "R" else 12.} for s in report.STM_PARAMETERS})
    unit(tmp_path, "resource-1", "resource", model_load_seconds=10.,
        inference_seconds=[1., 2., 3.], scoring_seconds=[4., 5., 6.], peak_vram_bytes=1234,
        retirement_profile={s: [{"total_seconds": v, "compression_seconds": v / 2} for v in [2., 3., 4.]]
                            for s in report.STM_PARAMETERS},
        head_profile=[{"shape": s, "fd_strength": 0 if s == "R" else 12.,
                       "fit_seconds": 2., "fit_p90_seconds": 3., "fit_samples_seconds": [1., 2., 3.]}
                      for s in report.STM_PARAMETERS])
    outputs = report._cost_outputs(report.load_report(tmp_path))
    text, markup = shown(outputs), shown(outputs, "text/html")
    assert "Inference Median (s): 2" in text and "Scoring p90 (s): 6" in text
    assert text.count("Fit Median (s): 2") == 5 and text.count("Retire p90 (s): 4") == 5
    assert "Compression Median (s): 1.5" in text
    assert "[1.0, 2.0, 3.0]" not in markup and "fit_samples_seconds" not in markup
    assert markup.count("<tbody><tr>") == 1 and markup.count("</tr>") == 8


def test_saved_heldout_metrics_and_inner_gradient_qualification_remain_compact(tmp_path):
    path = trajectory(tmp_path, metrics=[{"n": 100, "age_mean": .5, "inner": [
        {"fd_data_ltm_ratio": 0., "fd_data_stm_ratio": None, "data_gradient_stm_near_zero": True,
         "fd_gradient_ltm_norm": 0., "ewc_proposal_difference": .2} for _ in range(3)]}])
    def change(value):
        for panel in value["evaluations"]:
            for e in panel["episodes"]:
                e.update(heldout_actor_nll=1., heldout_critic_nll=2., heldout_critic_disagreement=.1,
                         heldout_td_rmse=.2, heldout_reference="learner_version + current detached TD design; RNG restored")
    update(path, change)
    snapshot = report.load_report(tmp_path)
    assert report.endpoint_rows(snapshot)[0]["heldout_td_rmse"] == .2
    text = shown(report._health_outputs(snapshot))
    assert "Near-zero STM data gradients: 3" in text and "Median fd_data_ltm_ratio: 0" in text
    assert "Median fd_data_stm_ratio:" not in text
    assert "not common fixed-target predictive risk" in text and "zero direct LTM gradient" in text


def test_area_interpolates_actual_n_and_reports_baseline_gain_compute_and_parameters(tmp_path):
    trajectory(tmp_path)
    trajectory(tmp_path, "A1", offset=2.)
    rows = report.area_rows(report.load_report(tmp_path))
    control = next(r for r in rows if r["Condition"] == "R")
    actor = next(r for r in rows if r["Condition"] == "A1")
    assert control["Budget-averaged return"] == pytest.approx(2.)  # y = 1.5 + n/1024
    assert control["Baseline-relative gain"] == pytest.approx(.5)
    assert control["Compute ratio to R"] == 1
    assert actor["Budget-averaged return"] == pytest.approx(4. - 260 / 1024)
    assert actor["Area difference vs R"] == pytest.approx(2. - 260 / 1024)
    assert actor["LTM parameters"] == 4193 and actor["STM parameters"] == 135
    assert actor["Compute ratio to R"] == 1.5


def test_missing_baseline_or_checkpoint_never_extrapolates_area_or_fabricates_pairs(tmp_path):
    path = trajectory(tmp_path)
    update(path, lambda value: value.update(evaluations=[p for p in value["evaluations"] if p["n"] != 512]))
    assert report.area_rows(report.load_report(tmp_path)) == []
    update(path, lambda value: value.update(evaluations=[p for p in value["evaluations"] if p["n"] != 0]))
    snapshot = report.load_report(tmp_path)
    assert report.evaluation_rows(snapshot) == report.endpoint_rows(snapshot) == []


def test_retention_raw_unit_tolerance_seed_pairing_and_f_off_distinction(tmp_path, figures):
    trajectory(tmp_path, phase="assessment")
    trajectory(tmp_path, "A1", "assessment", offset=.75)
    trajectory(tmp_path, "F-off", "assessment", offset=1.5)
    trajectory(tmp_path, "R", "assessment", 1)
    trajectory(tmp_path, "A1", "assessment", 1, offset=-1.)
    snapshot = report.load_report(tmp_path)
    retention = report.retention_rows(snapshot)
    by_id = {(r["Condition"], r["Replica"]): r for r in retention}
    assert by_id["A1", 0]["Within 1 raw unit"] is True
    assert by_id["A1", 1]["Within 1 raw unit"] is True
    assert by_id["F-off", 0]["Within 1 raw unit"] is False
    assert by_id["F-off", 0]["Retention gap vs R"] == pytest.approx(1.5)
    comparisons = report.contrast_rows(snapshot)
    assert next(r for r in comparisons if r["Comparator"] == "F-off")["Paired change"] == pytest.approx(-.75)
    text = shown(report.result_outputs(snapshot))
    assert "R has no STM" in text and "trainable" in text and "not agent-level significance" in text
    assert "Descriptive mean change vs R: -0.125" in text


def test_mismatched_layouts_or_seed_do_not_claim_paired_comparisons(tmp_path):
    trajectory(tmp_path)
    path = trajectory(tmp_path, "A1")
    update(path, lambda value: [e.update(seed=e["seed"] + 100) for p in value["evaluations"] for e in p["episodes"]])
    snapshot = report.load_report(tmp_path)
    assert report.contrast_rows(snapshot) == []
    assert all(r["Area difference vs R"] is None for r in report.area_rows(snapshot) if r["Condition"] == "A1")
    update(path, lambda value: value["settings"].update(seed=999))
    assert report.contrast_rows(report.load_report(tmp_path)) == []


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e999", '"not numeric"', "true"])
def test_invalid_nonfinite_progress_fails(tmp_path, bad):
    (tmp_path / "progress.json").write_text('{"charged_seconds": ' + bad + '}')
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


@pytest.mark.parametrize("kind", ["schema", "operation", "settings", "shape", "replica", "seed", "phase", "recipe",
    "denominator", "duplicate_layout", "changed_common", "acquired", "guidance", "success", "duplicate_trajectory", "fd_off"])
def test_invalid_summary_schema_fails_clearly(tmp_path, kind):
    path = trajectory(tmp_path)
    def change(value):
        if kind == "schema":
            value["schema_version"] = 2
        elif kind == "operation":
            value["operation"] = "train"
        elif kind == "settings":
            value["settings"] = []
        elif kind in ("shape", "replica", "seed", "phase", "recipe"):
            value["settings"][kind] = {"shape": "unknown", "replica": True, "seed": -1,
                                       "phase": "validation", "recipe": []}[kind]
        elif kind == "denominator":
            value["evaluations"][1]["episodes"].pop()
        elif kind == "duplicate_layout":
            value["evaluations"][1]["episodes"][0]["seed"] = 1
        elif kind == "changed_common":
            value["evaluations"][1]["episodes"][0]["seed"] = 999
        elif kind == "acquired":
            value["evaluations"][1]["acquired_count"] = 255
        elif kind == "guidance":
            value["evaluations"][1]["episodes"][0]["guidance_active"] = True
        elif kind == "success":
            value["evaluations"][1]["episodes"][0]["success"] = 1
        elif kind == "fd_off":
            value["settings"].update(condition="F-off", shape="A1", recipe={"fd_strength": 3.})
    if kind == "duplicate_trajectory":
        trajectory(tmp_path, name="trajectory-duplicate")
    update(path, change)
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


@pytest.mark.parametrize("kind", ["summary", "manifest", "marker", "missing_summary", "symlink"])
def test_lightweight_seal_verification_detects_tampering(tmp_path, kind):
    path = unit(tmp_path, "software-1")
    if kind == "summary":
        with (path / "summary.json").open("ab") as handle:
            handle.write(b" ")
    elif kind == "manifest":
        write(path / "manifest.json", {"status": "incomplete"})
    elif kind == "marker":
        (path / "COMPLETED").write_text("")
    elif kind == "missing_summary":
        (path / "summary.json").unlink()
    else:
        (tmp_path / "units/linked").symlink_to(path, target_is_directory=True)
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


def test_large_trajectory_exception_keeps_ordinary_byte_and_node_bounds(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "MAX_JSON_BYTES", 1024)
    monkeypatch.setattr(report, "MAX_LARGE_BYTES", 64 * 1024)
    monkeypatch.setattr(report, "MAX_JSON_NODES", 30)
    path = trajectory(tmp_path, metrics=[{"n": i, "note": "x" * 100} for i in range(50)])
    assert len(report.load_report(tmp_path)["units"]) == 1
    monkeypatch.setattr(report, "MAX_LARGE_NODES", 50)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)
    monkeypatch.setattr(report, "MAX_LARGE_NODES", 2_000_000)
    monkeypatch.setattr(report, "MAX_LARGE_BYTES", 1024)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)
    (path / "COMPLETED").unlink()
    unit(tmp_path, "software-1", notes="x" * 1500)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)


def test_large_calibration_exception_is_still_schema_and_complexity_bounded(tmp_path, monkeypatch):
    assert report.MAX_TOTAL_BYTES == 512 * 1024**2
    monkeypatch.setattr(report, "MAX_JSON_BYTES", 1024)
    monkeypatch.setattr(report, "MAX_JSON_NODES", 30)
    path = unit(tmp_path, "calibration-1", "calibration", recipes={},
                candidates=[{"note": "x" * 100} for _ in range(50)])
    assert len(report.load_report(tmp_path)["units"]) == 1
    monkeypatch.setattr(report, "MAX_LARGE_NODES", 50)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)
    monkeypatch.setattr(report, "MAX_LARGE_NODES", 2_000_000)
    update(path, lambda value: value.update(operation="software"))
    with pytest.raises(report.ArtifactError, match="operation mismatch"):
        report.load_report(tmp_path)


@pytest.mark.parametrize("kind", ["nodes", "depth", "array", "total", "scan"])
def test_all_json_and_scan_complexity_limits_remain_bounded(tmp_path, monkeypatch, kind):
    if kind == "scan":
        unit(tmp_path, "one")
        monkeypatch.setattr(report, "MAX_SCAN_DIRS", 0)
    elif kind == "total":
        unit(tmp_path, "one")
        monkeypatch.setattr(report, "MAX_TOTAL_BYTES", 1)
    else:
        nested = 0
        for _ in range(26):
            nested = [nested]
        write(tmp_path / "progress.json", {"extra": nested if kind == "depth" else list(range(50))})
        if kind == "nodes":
            monkeypatch.setattr(report, "MAX_JSON_NODES", 20)
        elif kind == "array":
            monkeypatch.setattr(report, "MAX_ROWS", 20)
    with pytest.raises(report.ArtifactError, match="bound"):
        report.load_report(tmp_path)


def test_gallery_collapsed_hierarchy_three_per_group_and_payloads_never_read(tmp_path, monkeypatch):
    episodes = [episode(i, n=i, difficulty=0., preselected=i == 5, cue_text="turn left <now>",
        guidance_status="delivered", videos=[{"path": f"camera-{i}.mp4", "view": "camera"},
                                            {"path": f"topdown-{i}.mp4", "view": "top-down"}]) for i in range(7)]
    path = trajectory(tmp_path, episodes=episodes)
    for i in range(7):
        (path / f"camera-{i}.mp4").write_bytes(b"link only")
        (path / f"topdown-{i}.mp4").write_bytes(b"link only")
    (path / "state.pt").write_bytes(b"never open")
    original = Path.open
    def guard(file, *args, **kwargs):
        assert file.name in {"progress.json", "summary.json", "manifest.json", "COMPLETED"}
        return original(file, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guard)
    snapshot = report.load_report(tmp_path)
    outputs = report.recording_outputs(snapshot, tmp_path)
    markup, text = shown(outputs, "text/html"), shown(outputs)
    assert ' open' not in markup and '<summary>R: Replay/EWC (no STM)</summary>' in markup
    assert '<summary>development / replica 0 / seed 100</summary>' in markup
    assert '<summary>training</summary>' in markup and '<summary>unassisted evaluation</summary>' in markup
    assert 'R / development 0 / training / initial / failure: 3 clips' in text
    assert markup.count('.mp4') == 6 and 'camera-5.mp4' in markup and 'camera-3.mp4' not in markup
    assert '&lt;now&gt;' in markup and '<now>' not in markup
    assert 'no recorded examples' in text


def test_shared_baseline_recordings_link_to_their_sealed_origin(tmp_path):
    initial = [p for p in panels() if p["n"] == 0]
    initial[0]["episodes"][0]["videos"] = [{"path": "original.mp4", "selection": "preselected"}]
    baseline = unit(tmp_path, "baseline-development0", "baseline",
        settings={"phase": "development", "replica": 0}, evaluations=initial)
    (baseline / "original.mp4").write_bytes(b"do not open")
    path = trajectory(tmp_path)
    update(path, lambda value: value.update(initial_evaluations=initial,
        evaluations=[p for p in value["evaluations"] if p["n"] != 0]))
    markup = shown(report.recording_outputs(report.load_report(tmp_path), tmp_path), "text/html")
    assert "baseline-development0/original.mp4" in markup
    assert "trajectory-development-0-R/original.mp4" not in markup


def test_evaluation_gallery_keeps_before_mid_and_after_learning_clips(tmp_path):
    path = trajectory(tmp_path)
    def add_videos(value):
        for panel in value["evaluations"]:
            if panel["environment"] == "initial_A" and panel["n"] in (0, 512, 1024):
                for i, row in enumerate(panel["episodes"][:4]):
                    row["videos"] = [{"path": f"eval-{panel['n']}-{i}.mp4"}]
    update(path, add_videos)
    for n in (0, 512, 1024):
        for i in range(4):
            (path / f"eval-{n}-{i}.mp4").touch()
    markup = shown(report.recording_outputs(report.load_report(tmp_path), tmp_path), "text/html")
    for n, stage in ((0, "Before learning"), (512, "Mid-learning"), (1024, "After learning")):
        assert stage in markup
        assert f"eval-{n}-0.mp4" in markup and f"eval-{n}-2.mp4" in markup
        assert f"eval-{n}-3.mp4" not in markup


def test_notebook_refresh_preserves_history_and_is_idempotent(tmp_path, figures):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    book = dict(nbformat.v4.new_notebook(metadata={"custom": {"keep": 1}}, cells=[
        nbformat.v4.new_markdown_cell("# Historical Fix10 Conclusion", id="history"),
        nbformat.v4.new_code_cell("print('past')", id="plan19-phase3-fix11-progress", execution_count=3,
            outputs=[nbformat.v4.new_output("stream", name="stdout", text="past\n")])]))
    book["cells"][1]["source"] = ["print(", "'past')"]
    base = write(root / "history.ipynb", book)
    original = base.read_bytes()
    report.build_notebook(root, output)
    first = json.loads(output.read_text())
    assert first["cells"][:2] == book["cells"] and first["metadata"] == book["metadata"]
    assert first["cells"][3]["id"].endswith("-new")
    assert all(c["metadata"].get(report._TAG) for c in first["cells"][2:])
    assert "display_progress" in first["cells"][3]["source"]
    assert "STM Shape And Retention-Calibrated Learning" in first["cells"][2]["source"]
    assert "Design In Brief" in first["cells"][2]["source"]
    assert first["cells"][-2]["outputs"][0]["data"]["text/html"].startswith("<h4>Recordings</h4>")
    report.build_notebook(root, output, base_notebook=base)
    assert json.loads(output.read_text()) == first
    first["cells"].append(dict(nbformat.v4.new_markdown_cell("User note", id="note")))
    write(output, first)
    write(root / "progress.json", {"charged_seconds": 7200})
    report.build_notebook(root, output)
    updated = json.loads(output.read_text())
    assert [c for c in updated["cells"] if not c["metadata"].get(report._TAG)] == book["cells"] + [first["cells"][-1]]
    assert len(updated["cells"]) == len(first["cells"])
    assert "Charged hours: 2" in shown(updated["cells"][-3]["outputs"])
    assert base.read_bytes() == original
    nbformat.validate(copy.deepcopy(updated))


def test_learning_plots_explain_condition_ids(tmp_path, figures):
    for condition in ("R", "A1", "H1"):
        trajectory(tmp_path, condition)
    outputs = report._learning_outputs(report.load_report(tmp_path))
    text = shown(outputs)
    assert "R = replay/EWC without STM" in text
    assert "H1 = rank-1 STM on the actor and both critics" in text
    labels = figures[0].axes[1].get_legend_handles_labels()[1]
    assert any(label.startswith("A1: Actor r1 FD") for label in labels)
    assert any(label.startswith("H1: All-heads r1 FD") for label in labels)
    assert any(label.startswith("R: Replay/EWC (no STM)") for label in labels)
    assert not any("trajectory-" in label for label in labels)


def test_completed_notebook_is_concise_and_keeps_machine_detail_in_artifacts(tmp_path, figures):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    complete(root)
    path = root / "units/trajectory-development-0-R"
    marker = "FULL_DIAGNOSTIC_ARRAY_MUST_NOT_APPEAR"
    update(path, lambda value: value.update(metrics=[{"n": 0, "note": marker * 100} for _ in range(100)]))
    before = (path / "summary.json").read_bytes()
    report.build_notebook(root, output)
    assert marker not in output.read_text() and output.stat().st_size < 500_000
    assert (path / "summary.json").read_bytes() == before
    assert "Completed" in output.read_text() and "4193" in output.read_text()


def test_base_and_immutable_artifacts_cannot_be_overwritten(tmp_path):
    root = tmp_path / "run"
    base = write(root / "history.ipynb", dict(nbformat.v4.new_notebook()))
    with pytest.raises(report.ArtifactError, match="history"):
        report.build_notebook(root, base)
    path = unit(root, "sealed")
    with pytest.raises(report.ArtifactError, match="immutable"):
        report.build_notebook(root, path / "report.ipynb")
