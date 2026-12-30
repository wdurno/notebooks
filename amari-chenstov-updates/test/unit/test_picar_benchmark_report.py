import base64
import json
from pathlib import Path

import nbformat
import pytest

from numerical_experiment.picar_benchmark import report, storage


@pytest.fixture
def paths(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    status = dict(run_id="plan24-fixture", phase="1B", state="running", operation="Assess student",
                  updated_at="2026-12-24T09:00:00+00:00", process_id=42, elapsed_hours=2.25,
                  cap_hours=672, stage_limit_hours=48, next_job="Assessment", done=1, total=3,
                  log="operation log.txt", free_gib=150, device="cuda",
                  vram={"used_mib": 3000, "total_mib": 12282}, message="Waiting for the next shard")
    (root / "status.json").write_text(json.dumps(status))
    (root / "events.jsonl").touch()
    return root, tmp_path / "notebooks" / "live.ipynb"


def _emit(root, kind, ident, *, time="2026-12-24T08:00:00+00:00", **payload):
    event = dict(id=ident, type=kind, time=time, phase="1B", **payload)
    with (root / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event) + "\n")


def _panel(root, ident, source, split, trials, successes):
    _emit(root, "foundation", ident, source=source, split=split, successes=successes, trials=trials,
          stage="instructed_driving", active_seconds=2.5, intervals=40)


def _notebook(output):
    book = nbformat.read(output, as_version=4)
    nbformat.validate(book)
    return book


def test_publish_artifact_only_status_and_aggregates(paths):
    root, output = paths
    _panel(root, "teacher-pilot-0000", "teacher", "pilot", {"left": 8, "right": 8}, {"left": 5, "right": 7})
    _panel(root, "teacher-training-0000", "teacher", "training", {"left": 4, "right": 4}, {"left": 4, "right": 4})
    _panel(root, "student-assessment-0000", "student", "assessment", {"near": 4, "far": 4}, {"near": 3})
    _panel(root, "student-assessment-0001", "student", "assessment", {"near": 6, "far": 6}, {"near": 5})
    _emit(root, "fit", "fit-20", update=20, train_loss=0.25, valid_loss=0.375)
    _emit(root, "gate", "gate-1B", message="Instructed evidence is provisional.")
    _emit(root, "block_completed", "block-abc", block="abc")
    with (root / "events.jsonl").open("ab") as stream:
        stream.write(b'{"id":"uncommitted"}')
    input_bytes = [p.read_bytes() for p in (root / "status.json", root / "events.jsonl")]

    assert report.publish(root=str(root), output=output) == output
    book = _notebook(output)
    assert [cell.cell_type for cell in book.cells] == ["markdown", "markdown", "markdown"]
    status, warnings, foundation = [cell.source for cell in book.cells]
    for detail in ("1/3 done; 2 remaining", "Phase 1B", "Heartbeat:", "Published:", "2.25 h",
                   "3000/12282 MiB", "Waiting for the next shard", "Instructed evidence is provisional.",
                   "**Committed events:** 7", "foundation: 4", "trailing event", "operation%20log.txt",
                   "PLAN24_HANDOFF.md#detached-launch-and-resume"):
        assert detail in status
    assert "No warnings recorded" in warnings
    assert "pilot /" in foundation and "training /" in foundation
    assert "8/10 | 0/10 | Not measured | Not measured | 80 | 5" in foundation
    assert "5/8 | 7/8" in foundation
    assert "update 20; train loss 0.25; validation loss 0.375" in foundation
    assert base64.b64decode(book.cells[-1].attachments["foundation.png"]["image/png"]).startswith(b"\x89PNG\r\n\x1a\n")
    assert [p.read_bytes() for p in (root / "status.json", root / "events.jsonl")] == input_bytes

    before = report._plot.cache_info()
    report.publish(root, output)
    assert report._plot.cache_info().hits == before.hits + 1


def test_groups_recent_warnings_with_resolution(paths):
    root, output = paths
    low = dict(code="disk", message="Low | disk", severity="error", impact="Dispatch held",
               action="Recheck headroom", needs_intervention=True)
    _emit(root, "warning", "first", time="2026-12-24T07:00:00+00:00", **low)
    _emit(root, "warning", "last", time="2026-12-24T09:00:00+00:00", **low)
    _emit(root, "warning", "old", code="worker", message="Worker was unreachable")
    _emit(root, "warning_resolved", "resolved", code="worker")
    report.publish(root, output)
    source = _notebook(output).cells[1].source
    assert "1 open" in source
    assert r"error: Low \| disk" in source
    assert "07:00:00+00:00 / 2026-12-24T09:00:00+00:00 | 2 | Dispatch held / Recheck headroom | Needed" in source
    assert "Worker was unreachable" in source and "Resolved" in source


def test_confirmation_keeps_foundation_and_reports_sealed_gates(paths):
    root, output = paths
    parent, source = root.parent / "foundation", root.parent / "original-critic"
    parent.mkdir()
    _panel(parent, "teacher-pilot", "teacher", "pilot", {"left": 8}, {"left": 5})
    storage.write(source / "repair-contract.json", {"parent": str(parent)})
    storage.write(root / "confirmation-contract.json", {"source": str(source)})
    with storage.unit(root, "fresh-critic-gate") as pending:
        storage.write(pending / "summary.json", dict(complete=64, episodes=64, transitions=831, tails=12,
                                                    before_mse=.05, after_mse=.0004, passed=True))
    with storage.unit(root, "incumbent-ready") as pending:
        storage.write(pending / "summary.json", dict(numerics=dict(fisher_trace=93., probe_penalty=.0001)))

    report.publish(root, output)
    cells = {cell.id: cell.source for cell in _notebook(output).cells}
    assert "5/8" in cells["plan24-foundation"]
    text = cells["plan24-incumbent-confirmation"]
    assert "64/64 complete episodes" in text
    assert "0.05 before, 0.0004 after (passed)" in text
    assert "Initial Fisher trace | 93" in text
    assert "No Phase 2 teaching was run" in text


def test_refresh_preserves_manual_cells_and_metadata(paths):
    root, output = paths
    report.publish(root, output)
    book = _notebook(output)
    old_status_id = book.cells[0].id
    note = nbformat.v4.new_markdown_cell("Owner note", id="plan24-extra", metadata={"custom": True})
    code = nbformat.v4.new_code_cell("print('keep')", id="owner-code", execution_count=4,
                                     outputs=[nbformat.v4.new_output("stream", name="stdout", text="keep\n")])
    book.cells.insert(1, note)
    book.cells.append(code)
    book.metadata["owner"] = {"keep": True}
    nbformat.write(book, output)

    _emit(root, "warning", "w", message="New warning")
    assert report.publish(root, output) == output
    live = _notebook(output)
    assert live.cells[0].id == old_status_id
    assert live.cells[1] == note and live.cells[-1] == code
    assert live.metadata["owner"] == {"keep": True}
    assert "New warning" in live.cells[2].source


@pytest.mark.parametrize("concurrent", [False, True])
def test_conflict_preserves_primary_and_publishes_sibling(paths, monkeypatch, caplog, concurrent):
    root, output = paths
    report.publish(root, output)
    book = _notebook(output)
    manual = nbformat.v4.new_markdown_cell("Keep this note")
    book.cells.insert(1, manual)
    if concurrent:
        render = report._results

        def edit_during_render(*args):
            nbformat.write(book, output)
            return render(*args)

        monkeypatch.setattr(report, "_results", edit_during_render)
    else:
        book.cells[0].source += "\nMy edit in the generated content"
        nbformat.write(book, output)

    expected = nbformat.writes(book).encode()
    sibling = report.publish(root=root, output=output)
    assert sibling != output and sibling.parent == output.parent
    assert sibling.name.startswith("live.plan24-conflict-")
    assert str(sibling) in caplog.text
    assert _notebook(output) == book
    assert output.read_bytes().rstrip() == expected.rstrip()
    published = _notebook(sibling)
    assert manual in published.cells
    assert any("Publication conflict" in cell.source for cell in published.cells)
    assert not list(output.parent.glob(".plan24-*.tmp"))


def test_invalid_existing_notebook_is_not_repaired(paths):
    root, output = paths
    report.publish(root, output)
    book = _notebook(output)
    book.cells[1].id = book.cells[0].id
    raw = json.dumps(book).encode()
    output.write_bytes(raw)
    with pytest.raises(ValueError, match="duplicate notebook cell IDs"):
        report.publish(root, output)
    assert output.read_bytes() == raw
    assert "publication failed" in output.with_suffix(".status.txt").read_text()


@pytest.mark.parametrize("fault", ["schema", "event", "counts"])
def test_rejects_invalid_committed_artifacts_without_replacing_output(paths, fault):
    root, output = paths
    report.publish(root, output)
    previous = output.read_bytes()
    if fault == "schema":
        status = root / "status.json"
        status.write_text(json.dumps(dict(json.loads(status.read_text()), schema_version=999)))
        match = "unsupported schema_version"
    elif fault == "event":
        (root / "events.jsonl").write_text("{bad JSON}\n")
        match = "events.jsonl:1"
    else:
        _panel(root, "bad-count", "teacher", "pilot", {"near": 3}, {"near": 4})
        match = "invalid foundation counts"
    with pytest.raises(ValueError, match=match):
        report.publish(root, output)
    assert output.read_bytes() == previous


def test_atomic_replace_failure_keeps_last_good_notebook(paths, monkeypatch):
    root, output = paths
    report.publish(root, output)
    previous = output.read_bytes()
    original_replace = report.os.replace

    def reject_notebook(staged, target):
        assert Path(staged).parent == target.parent
        if target == output:
            assert output.read_bytes() == previous
            _notebook(staged)
            raise OSError("simulated publication failure")
        original_replace(staged, target)

    monkeypatch.setattr(report.os, "replace", reject_notebook)
    with pytest.raises(OSError, match="simulated publication failure"):
        report.publish(root, output)
    assert output.read_bytes() == previous
    assert "Waiting for the next shard" in output.with_suffix(".status.txt").read_text()
    assert not list(output.parent.glob(".plan24-*.tmp"))


def test_can_report_before_first_event(paths):
    root, output = paths
    (root / "events.jsonl").unlink()
    report.publish(root, output)
    assert "No event journal yet" in _notebook(output).cells[0].source


def test_restart_keeps_managed_section_until_results_replay(paths):
    root, output = paths
    _emit(root, "repair_point", "original", arm="ordinary", budget=16000,
          panel="ordinary-16000", counts={k: [10, 16] for k in report._CHOICES})
    assert report.publish(root, output) == output
    source = _notebook(output).cells[-1].source
    (root / "events.jsonl").write_text("")
    assert report.publish(root, output) == output
    assert _notebook(output).cells[-1].source == source


def test_long_fit_figure_uses_update_axis_and_archived_start():
    counts = {k: [12, 16] for k in report._CHOICES}
    rows = [dict(arm="ordinary", panel="ordinary-16000", counts=counts),
            dict(arm="ordinary", panel="long-ordinary-2400", counts=counts)]
    text, attachments = report._long_curves(rows)
    assert "| Ordinary | 1,200 |" in text
    assert "| Ordinary | 2,400 |" in text
    assert "| 48/64 |" in text
    assert "long-fit.png" in attachments
