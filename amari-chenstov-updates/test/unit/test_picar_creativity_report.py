import json
from pathlib import Path
import subprocess
import sys

import pytest

from numerical_experiment.picar_creativity import report


def write(root, payload):
    root.mkdir(exist_ok=True)
    (root / report.SNAPSHOT_NAME).write_text(json.dumps(payload), encoding="utf-8")


def snapshot(**fields):
    return {"schema_version": 1, "refreshed_at": "2026-12-22T19:00:00Z",
            "progress": {"phase": 3, "status": "running", "condition": "C", "n": 256, "fitted_prefix": 250,
                         "accepted_decisions": 248, "pending_rows": 6, "completed_intervals": 2304,
                         "charged_seconds": 3600, "remaining_seconds": 27 * 3600, "forecast_seconds": 24 * 3600},
            **fields}


def starts(difficulty):
    return [f"{difficulty[0]}-{n}" for n in range(8)]


def panel(difficulty, n, offset, *, complete=True):
    layouts = []
    size = 8 if n in (0, 2048) else 4
    for i, layout_id in enumerate(starts(difficulty)[:size]):
        blocked = difficulty == "Final A" or i % 2 == 0
        layouts.append({"layout_id": layout_id, "blocked": blocked, "clean_success": offset > 1 and i == 0,
                        "clean_passage": offset > 0 and i == 0 if blocked else None,
                        "discounted_return": offset + (100 if i >= 4 else 0)})
    return {"difficulty": difficulty, "complete": complete, "layouts": layouts if complete else layouts[:1]}


def checkpoint(condition, n, offset, *, complete=True):
    return {"condition": condition, "n": n, "fitted_prefix": n, "accepted_decisions": n,
            "simulated_seconds": n * .95, "panels": [panel(d, n, offset, complete=complete) for d in report.DIFFICULTIES]}


def study():
    values = {"R": [0, 1, 1, 3, 3, 3], "C": [0, 3, 2, 3, 3, 4], "V": [0, 4, 2, 2, 2, 2],
              "HR": [0, 0, 0, 0, 0, 0], "HC": [0, 1, 1, 2, 2, 2]}
    return snapshot(shared_baseline_verified=True, common_layout_ids={d: starts(d)[:4] for d in report.DIFFICULTIES},
                    checkpoints=[checkpoint("shared", 0, 0)] +
                    [checkpoint(c, n, v) for c, series in values.items() for n, v in zip(report.CHECKPOINTS[1:], series[1:])])


def shown(outputs, mime="text/plain"):
    return "\n".join(output["data"].get(mime, "") for output in outputs)


def test_import_and_load_are_scalar_only(tmp_path):
    write(tmp_path, study())
    code = """
import sys
import importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'numpy', 'mujoco', 'transformers', 'PIL', 'matplotlib', 'nbformat'):
            raise RuntimeError('unexpected import ' + fullname)
sys.meta_path.insert(0, Block())
from numerical_experiment.picar_creativity import report
snapshot = report.load_report(sys.argv[1])
assert len(snapshot['checkpoints']) == 26
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, cwd=report.PROJECT)


def test_only_snapshot_file_is_read(tmp_path, monkeypatch):
    write(tmp_path, study())
    for name in ("model.pt", "journal.jsonl", "progress.json", "COMPLETED", "movie.mp4"):
        (tmp_path / name).write_bytes(b"should not be read")
    opened = []
    original = Path.open

    def track(path, *args, **kwargs):
        if path.is_relative_to(tmp_path):
            opened.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    report.load_report(tmp_path)
    assert opened == [report.SNAPSHOT_NAME]


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(schema_version=2), "schema_version"),
    (lambda d: d.update(refreshed_at="2026-12-22"), "timestamp"),
    (lambda d: d.update(shared_baseline_verified=False), "verified initialization"),
    (lambda d: d["checkpoints"].append(d["checkpoints"][-1]), "duplicate checkpoint"),
    (lambda d: d["checkpoints"][1].update(fitted_prefix=257), "later experience"),
    (lambda d: d["checkpoints"][1]["panels"][0]["layouts"].pop(), "incompatible layout IDs or count"),
    (lambda d: d["checkpoints"][5]["panels"][0]["layouts"][-1].update(layout_id="unpaired"), "unpaired endpoint"),
    (lambda d: d["checkpoints"][1]["panels"][0]["layouts"][0].update(blocked=False, clean_passage=None), "obstruction mismatch"),
    (lambda d: d["checkpoints"][1]["panels"][0]["layouts"][1].update(clean_passage=False), "open starts"),
    (lambda d: d["checkpoints"][1]["panels"][0]["layouts"][0].update(discounted_return=float("nan")), "finite discounted_return"),
    (lambda d: d.update(diagnostics=[{"label": "test", "value": 1}] * 25), "at most 24"),
    (lambda d: d.update(details=[{"path": "../outside.txt", "label": "outside"}]), "stay in the run root"),
])
def test_incompatible_or_unpaired_snapshot_fails(tmp_path, mutate, match):
    data = study()
    mutate(data)
    write(tmp_path, data)
    with pytest.raises(report.ArtifactError, match=match):
        report.load_report(tmp_path)


def test_bounded_snapshot_and_duplicate_json_keys(tmp_path, monkeypatch):
    path = tmp_path / report.SNAPSHOT_NAME
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(report.ArtifactError, match="duplicate JSON key"):
        report.load_report(tmp_path)
    monkeypatch.setattr(report, "MAX_SNAPSHOT_BYTES", 8)
    with pytest.raises(report.ArtifactError, match="exceeds 8 bytes"):
        report.load_report(tmp_path)


def test_partial_checkpoint_does_not_substitute_for_an_endpoint(tmp_path):
    data = study()
    data["checkpoints"][5] = checkpoint("R", 2048, 3, complete=False)
    data["progress"]["status"] = "completed"
    write(tmp_path, data)
    view = report.load_report(tmp_path)
    index = report._index(view)
    assert not report._block_complete(view)
    assert not report._panel(index, "R", 2048, "Final A")
    assert not report._contrasts(view, index)["C - R"]
    assert report._contrasts(view, index)["HC - HR"]["Final A"] == (2, 1, 8, 1, 8)


def test_paired_outcomes_use_all_eight_but_longitudinal_uses_common_four(tmp_path):
    write(tmp_path, study())
    view = report.load_report(tmp_path)
    index = report._index(view)
    assert report._block_complete(view)
    assert report._curves(view, index, "Final A")["C"][2048]["return"] == 4
    assert report._summary(report._panel(index, "C", 2048, "Final A"))["return"] == 54
    assert report._contrasts(view, index)["C - R"]["Initial A"] == (1, 0, 8, 0, 4)
    assert report._contrasts(view, index)["Coaching interaction"]["Final A"] == (1, 1, 8, 1, 8)


def test_crossing_requires_sustained_gain_and_reference_improvement(tmp_path):
    pytest.importorskip("nbformat")
    write(tmp_path, study())
    view = report.load_report(tmp_path)
    text = shown(report._area_and_crossings(view, report._index(view)))
    assert "Initial A | C | R | 3 | 1024 | 1024" in text
    assert "Final A | V | R | 3 | Not reached | 1024" in text
    assert "Final A | HC | HR | 0 | Benchmark uninformative" in text
    assert "Early Check: 256" in text


def test_progress_timing_branch_examples_and_gallery_are_bounded(tmp_path):
    pytest.importorskip("nbformat")
    pytest.importorskip("matplotlib")
    timings = [{"stage": "service", "samples": 40, "p95_seconds": .87, "p99_seconds": .98, "fallback_rate": .01,
                "active_seconds": 3700, "forecast_seconds": 6000, "free_bytes": 2 * 1024**3}]
    branches = [{"case_id": "approach", "candidate": "ordinary", "ordinary": True, "observed_return": 3,
                 "preferred_return_gain": 0, "predicted_knowledge_gain": .1, "path": "ordinary.mp4"},
                {"case_id": "approach", "candidate": "turn", "ordinary": False, "observed_return": 2,
                 "preferred_return_gain": 1, "predicted_knowledge_gain": .2, "path": "turn.mp4", "critic_swap": True}]
    common = {"kind": "practice", "condition": "HC", "difficulty": "Final A", "outcome": "recovery"}
    recordings = [{**common, "label": "Outcome-selected", "path": "optional.mp4"}]
    recordings += [{**common, "label": stage.title(), "path": f"{stage} clip.mp4", "preselected": True,
                    "stage": stage, "guidance": "<turn left>"} for stage in ("early", "middle", "late")]
    recordings += [{**common, "label": "Unsafe link", "path": "unsafe.mp4"}]
    for row in branches + recordings[:-1]:
        (tmp_path / row["path"]).touch()
    external = tmp_path.parent / "external.mp4"
    external.touch()
    (tmp_path / "unsafe.mp4").symlink_to(external)
    write(tmp_path, snapshot(timing=timings, branches=branches, recordings=recordings))
    view = report.load_report(tmp_path)
    progress = shown(report.progress_outputs(view))
    assert "2,304 / 10,240" in progress and "Fitted prefix: 250" in progress and "27.00 h remaining" in progress
    diagnostics = shown(report.diagnostic_outputs(view))
    assert "0.87" in diagnostics and "1.0%" in diagnostics and "2 | 0.2 | 1" in diagnostics
    assert "lower observed return but greater gain" in diagnostics and "Critic swaps: 1/1" in diagnostics
    assert "1/1 non-tied within-situation rankings agree" in diagnostics
    gallery = shown(report.recording_outputs(view), "text/html")
    assert "<th>Ordinary</th><th>Alternatives</th>" in gallery
    assert "early%20clip.mp4" in gallery and "&lt;turn left&gt;" in gallery
    assert gallery.count("Guidance:") == 3 and "optional.mp4" not in gallery and "unsafe.mp4" not in gallery


def test_notebook_publishes_atomically_and_preserves_existing_cells(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("matplotlib")
    root, target = tmp_path / "run", tmp_path / "published.ipynb"
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell("Personal notes", id="plan22-intro")])
    nbformat.write(notebook, target)
    assert report.build_notebook(root, target) == target
    assert "Awaiting the first published" in target.read_text()
    write(root, study())
    report.build_notebook(root, target)
    original = target.read_bytes()
    report.build_notebook(root, target)
    assert target.read_bytes() == original
    book = nbformat.read(target, as_version=4)
    assert book.cells[0].source == "Personal notes"
    assert len({cell.id for cell in book.cells}) == len(book.cells)
    assert sum("image/png" in o.data for c in book.cells if c.cell_type == "code" for o in c.outputs) >= 3
    assert not list(tmp_path.glob(".plan22-report-*"))
    write(root, {"schema_version": 99})
    with pytest.raises(report.ArtifactError):
        report.build_notebook(root, target)
    assert target.read_bytes() == original


def test_cannot_publish_inside_completed_artifacts(tmp_path):
    pytest.importorskip("nbformat")
    (tmp_path / "COMPLETED").touch()
    with pytest.raises(report.ArtifactError, match="immutable"):
        report.build_notebook(tmp_path / "missing", tmp_path / "new.ipynb")


def test_cli_reports_incompatible_snapshot_without_writing_a_notebook(tmp_path, capsys):
    pytest.importorskip("nbformat")
    target = tmp_path / "results.ipynb"
    write(tmp_path, snapshot(schema_version=2))
    with pytest.raises(SystemExit) as exc:
        report.main(["--root", str(tmp_path), "--notebook", str(target)])
    assert exc.value.code == 1
    assert "incompatible schema_version" in capsys.readouterr().err
    assert not target.exists()
