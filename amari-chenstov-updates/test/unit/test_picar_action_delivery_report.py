"""Bounded scalar readers and chronological Fix12 notebook refreshes."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from numerical_experiment.picar_action_delivery import live_report, report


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


def unit(root, name, operation="software", settings=None, sealed=True, **fields):
    path = root / "units" / name
    settings = settings or {}
    write(path / "config.json", {"operation": operation, "settings": settings})
    write(path / "summary.json", {"version": "producer", "schema_version": 1,
        "operation": operation, "settings": settings, "unit_path": str(path), **fields})
    if sealed:
        seal(path)
    return path


def episode(seed, **fields):
    return {"seed": seed, "episode_id": f"episode-{seed}", "success": False,
            "task_return": float(seed), "videos": [], **fields}


def panels(offset=0.):
    return [{"environment": environment, "n": n, "acquired_count": 0 if n == 0 else n + 16,
             "episodes": [episode(i, task_return=i + (offset if n else 0))
                          for i in range(8 if n in (0, 1024) else 4)]}
            for environment in report.ENVIRONMENTS for n in report.CHECKPOINTS]


def trajectory(root, condition="R", phase="assessment", replica=0, offset=0., **fields):
    settings = {"condition": condition, "shape": "R" if condition == "R" else "H1",
        "phase": phase, "replica": replica, "seed": 100 + replica,
        "recipe": {"fd_strength": 12. if condition == "F" else 0.}}
    return unit(root, f"trajectory-{phase}-{replica}-{condition}", "trajectory", settings,
                n=1040, evaluations=panels(offset), **fields)


def shown(outputs, mime="text/plain"):
    return "\n".join(o["data"].get(mime, "") for o in outputs)


@pytest.fixture
def figures(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    saved = []
    monkeypatch.setattr(report, "_figure", lambda fig, caption: saved.append(fig) or report._html("", caption))
    return saved


def test_import_and_missing_root_do_not_import_gpu_or_numerical_packages(tmp_path):
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'transformers', 'cv2', 'pybullet'}:
            raise AssertionError(fullname)
        if fullname.startswith('numerical_experiment.picar_action_delivery.') and fullname.rsplit('.', 1)[1] not in {'report', 'live_report'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_action_delivery import report, live_report
assert not report.load_report(sys.argv[1])['complete']
"""
    root = tmp_path / "absent"
    subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True, check=True)
    assert not root.exists()


def test_early_implementation_snapshot_and_unsealed_summary_are_read_only(tmp_path, figures):
    path = unit(tmp_path, "audit-running", "audit", sealed=False)
    (path / "summary.json").write_text("not yet evidence")
    write(tmp_path / "progress.json", {"schema_version": 1, "status": "running", "stage": "implementation",
        "charged_seconds": 3600, "max_hours": 24, "active_progress": {"n": 123},
        "planned_trajectories": 12, "forecast": {"remaining_hours": [18, 22]},
        "decisions": [{"reason": "serial_shared_vision"}]})
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    snapshot = report.load_report(tmp_path)
    assert not snapshot["complete"] and snapshot["units"] == []
    text = shown(report.progress_outputs(snapshot))
    assert "implementation" in text and "Acquisitions: 123" in text and "Charged hours: 1" in text
    assert "18--22 h" in text and "serial_shared_vision" in text
    assert "pending" in shown(report.result_outputs(snapshot)).lower()
    assert {p: p.read_bytes() for p in before} == before


def test_integer_episode_schema_readiness_failure_and_gallery(tmp_path, figures):
    path = unit(tmp_path, "readiness-one", "readiness", episodes=24,
        episode_summaries=[episode(1, videos=[{"path": "one.mp4"}])], passed=False,
        service_p95_seconds=.91, service_p99_seconds=1.2, maximum_fallback_streak=4,
        fallback_fraction=.08, nonstartup_intervals=200, service_samples=90)
    (path / "one.mp4").write_bytes(b"link only")
    unit(tmp_path, "coaching-one", "coaching", episodes=24, passed=True)
    snapshot = report.load_report(tmp_path)
    text = shown(report.result_outputs(snapshot))
    assert "Sustained Readiness: FAILED" in text and "paused" in text
    assert "0.91" in text and "1.2" in text and "0.08" in text
    assert "Longest streak (<3): 4" in text
    assert "one.mp4" in shown(report.recording_outputs(snapshot, tmp_path), "text/html")
    assert "FAILED" in report.conclusion(snapshot)


def test_sealed_partial_readiness_reports_stop_and_links_original_recordings(tmp_path, figures):
    origin = tmp_path/"units/readiness-origin"
    origin.mkdir(parents=True)
    (origin/"clip.mp4").write_bytes(b"saved episode")
    unit(tmp_path, "readiness_failure-one", "readiness", episodes=1, passed=False,
         early_failure=True, source_unit=str(origin), nonstartup_intervals=3,
         nonstartup_fallback_intervals=3, fallback_fraction=1., maximum_fallback_streak=3,
         service_p95_seconds=1.1, service_p99_seconds=1.1,
         episode_summaries=[episode(1, environment="initial_A", videos=[{"path": "clip.mp4"}])])
    snapshot = report.load_report(tmp_path)
    text = report.conclusion(snapshot)
    assert "FAILED" in text and "no comparative learning" in text
    assert "pending" not in text and "1 of 24" in text
    assert "clip.mp4" in shown(report.recording_outputs(snapshot, tmp_path), "text/html")


def test_readiness_gallery_is_timing_diagnosis_even_when_evaluation_true(tmp_path):
    path = unit(tmp_path, "readiness-one", "readiness", episodes=24, passed=False,
        episode_summaries=[episode(1, evaluation=True, guidance_status="coached", videos=[{"path": "advice.mp4"}]),
                           episode(2, evaluation=True, guidance_status="uncoached", videos=[{"path": "no-advice.mp4"}])])
    (path / "advice.mp4").touch()
    (path / "no-advice.mp4").touch()
    markup = shown(report.recording_outputs(report.load_report(tmp_path), tmp_path), "text/html")
    assert "timing diagnostic, advice available" in markup
    assert "timing diagnostic, no current advice" in markup
    assert "unassisted evaluation" not in markup


@pytest.mark.parametrize("kind", ["summary", "manifest", "marker", "config", "symlink", "schema", "operation"])
def test_scalar_seals_and_schemas_fail_clearly(tmp_path, kind):
    path = unit(tmp_path, "software-one")
    if kind in ("summary", "manifest", "config"):
        with (path / (kind + ".json")).open("ab") as handle:
            handle.write(b" " if kind != "config" else b" invalid")
    elif kind == "marker":
        (path / "COMPLETED").write_text("")
    elif kind == "symlink":
        (tmp_path / "units/linked").symlink_to(path, target_is_directory=True)
    else:
        value = json.loads((path / "summary.json").read_text())
        value["schema_version" if kind == "schema" else "operation"] = 2 if kind == "schema" else "train"
        write(path / "summary.json", value)
        seal(path)
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999", "true", '"1"'])
def test_nonfinite_or_nonnumeric_charge_rejected(tmp_path, value):
    (tmp_path / "progress.json").write_text('{"charged_seconds":' + value + '}')
    with pytest.raises(report.ArtifactError):
        report.load_report(tmp_path)


def test_reader_bounds_and_never_opens_checkpoints_journals_or_media(tmp_path, monkeypatch):
    path = unit(tmp_path, "software-one")
    for name in ("state.pt", "journal.jsonl", "video.mp4"):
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


def test_parity_reports_maxima_not_raw_checkpoint_arrays(tmp_path, figures):
    unit(tmp_path, "parity-one", "parity", passed=True,
         rows=[{"feature_max": .001, "actor_max": .002, "checkpoint_errors": [{"note": "RAW_ARRAY"}]},
               {"feature_max": .003, "actor_max": .001, "checkpoint_errors": []}])
    text = shown(report.result_outputs(report.load_report(tmp_path)))
    assert "feature_max: 0.003" in text and "actor_max: 0.002" in text
    assert "RAW_ARRAY" not in text


def test_completed_marker_and_final_audit_cannot_replace_missing_paired_scope(tmp_path):
    unit(tmp_path, "final_audit-one", "final_audit", passed=True)
    write(tmp_path / "progress.json", {"status": "completed", "completed_units": 1,
        "completed_trajectories": 0, "planned_trajectories": 0})
    assert not report.load_report(tmp_path)["complete"]


def test_frozen_old_repaired_eight_layouts_and_fresh_contrasts(tmp_path, figures):
    before = [p for p in panels() if p["n"] == 1024]
    after = copy.deepcopy(before)
    for panel in after:
        for e in panel["episodes"]:
            e["task_return"] += 2.
    unit(tmp_path, "frozen-one", "frozen", {"condition": "H2", "replica": 0, "shape": "H2"},
         evaluations=after, original_evaluations=before, learning=False)
    for condition, offset in (("R", 0.), ("O", .5), ("F", 1.)):
        trajectory(tmp_path, condition, offset=offset)
    snapshot = report.load_report(tmp_path)
    assert all(r["Paired change"] == 2. and r["Pairs"] == 8 for r in report.frozen_rows(snapshot))
    contrasts = report.contrast_rows(snapshot)
    assert next(r for r in contrasts if r["Condition"] == "F" and r["Comparator"] == "O")["Paired change"] == .5
    assert all(r["episodes"] == 4 for r in report.evaluation_rows(snapshot))
    text = shown(report.result_outputs(snapshot))
    assert "No Additional Learning" in text and "paired" in text
    assert len(figures) == 2
    conclusion = report.conclusion(snapshot)
    assert "2 raw return" in conclusion and "F-O final_A: 0.5" in conclusion
    assert "3 online seeds" not in conclusion


def test_gallery_collapsed_three_per_leaf_and_honest_empty_groups(tmp_path):
    episodes = [episode(i, n=100 + i, difficulty=0., preselected=i == 5,
                        videos=[{"path": f"clip-{i}.mp4"}]) for i in range(7)]
    path = trajectory(tmp_path, episodes=episodes)
    for i in range(7):
        (path / f"clip-{i}.mp4").touch()
    outputs = report.recording_outputs(report.load_report(tmp_path), tmp_path)
    markup = shown(outputs, "text/html")
    assert markup.count(".mp4") == 3 and "clip-5.mp4" in markup and "clip-3.mp4" not in markup
    assert " open" not in markup and "No recorded examples" in markup
    assert "new-learning" in markup and "Initial" in markup and "checkpoint" in markup


def test_refresh_replaces_only_tagged_cells_in_place_and_preserves_user_notes(tmp_path, figures):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    historical = dict(nbformat.v4.new_notebook(metadata={"custom": 1}, cells=[
        nbformat.v4.new_markdown_cell("Fix11 historical evidence", id="historic")]))
    base = write(root / "history.ipynb", historical)
    original = base.read_bytes()
    report.build_notebook(root, output)
    first = json.loads(output.read_text())
    assert first["cells"][0] == historical["cells"][0]
    assert first["metadata"] == historical["metadata"]
    note = dict(nbformat.v4.new_markdown_cell("Later user note", id="later"))
    first["cells"].append(note)
    write(output, first)
    report.build_notebook(root, output)
    second = json.loads(output.read_text())
    assert first == second and second["cells"][-1] == note
    assert base.read_bytes() == original
    assert sum(bool(c["metadata"].get(report._TAG)) for c in second["cells"]) == 5
    assert "Recordings" in shown(second["cells"][3]["outputs"])
    nbformat.validate(copy.deepcopy(second))


def test_cannot_overwrite_history_or_immutable_artifacts(tmp_path):
    root = tmp_path / "run"
    base = write(root / "history.ipynb", dict(nbformat.v4.new_notebook()))
    with pytest.raises(report.ArtifactError, match="history"):
        report.build_notebook(root, base)
    path = unit(root, "software-one")
    with pytest.raises(report.ArtifactError, match="immutable"):
        report.build_notebook(root, path / "report.ipynb")


def test_watchdog_once_and_interval_validation(tmp_path, figures):
    root = tmp_path / "run"
    write(root / "progress.json", {"status": "running", "stage": "implementation"})
    output = tmp_path / "report.ipynb"
    live_report.main(["--root", str(root), "--output", str(output), "--once"])
    assert output.is_file()
    with pytest.raises(SystemExit):
        live_report.main(["--interval", "0", "--once"])
