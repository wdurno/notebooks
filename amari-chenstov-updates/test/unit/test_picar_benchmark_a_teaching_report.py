import base64
import copy
from io import BytesIO
import json

import nbformat
from PIL import Image
import pytest

from numerical_experiment.picar_benchmark import a_teaching_report as teaching
from numerical_experiment.picar_benchmark import storage


@pytest.fixture
def paths(tmp_path):
    root = tmp_path / "repair"
    root.mkdir()
    note = tmp_path / "plan24_results.ipynb"
    code = nbformat.v4.new_code_cell("print('original panel')", id="panel-code", execution_count=3,
                                   outputs=[nbformat.v4.new_output("stream", name="stdout", text="old result\n")])
    code.metadata["custom"] = {"keep": [1, 2]}
    text = nbformat.v4.new_markdown_cell("Owner notes", id="owner-notes")
    text["attachments"] = {"old.txt": {"text/plain": "unchanged"}}
    book = nbformat.v4.new_notebook(cells=[code, text], metadata={"research": {"panel": "original"}})
    nbformat.write(book, note)
    # Preserve raw list-form sources too, not merely nbformat's normalized view.
    raw = json.loads(note.read_bytes())
    raw["cells"][0]["source"] = ["print('original ", "panel')"]
    note.write_text(json.dumps(raw))
    return root, note


def _seal(root, key, value):
    with storage.unit(root, key) as pending:
        storage.write(pending / "summary.json", value)


def _row(variant=0, **extra):
    return dict(label=teaching._CONDITIONS[variant][0], variant=variant, initial=.25,
                acquisition=.7, retained=.65, generic=.875, dock=.75, operational=True,
                provenance_ok=True, fd_hits=16, ewc_hits=12, seconds=45.432198,
                acquired=2400, intervals=2700, attention=37.654321, contacts=2,
                **extra)


def _read(note):
    book = json.loads(note.read_bytes())
    nbformat.validate(book)
    cells = {cell["metadata"][teaching._TAG]["section"]: cell for cell in book["cells"]
             if teaching._TAG in cell["metadata"]}
    return book, cells


def _snapshot(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("state", [None, "queued", "running", "paused", "held", "completed"])
def test_missing_artifacts_and_status_do_not_invent_results(paths, state):
    root, note = paths
    before = json.loads(note.read_bytes())
    if state:
        storage.write(root / "status.json", dict(state=state, message="Waiting for panel exit"))
    inputs = _snapshot(root)
    assert teaching.publish(root, note) == note
    book, cells = _read(note)
    assert book["cells"][:2] == before["cells"]
    assert book["metadata"] == before["metadata"]
    assert [cell["id"] for cell in book["cells"][-5:]] == [
        f"plan24-a-teaching-{name}" for name in teaching._SECTIONS]
    assert all(cell["cell_type"] == "markdown" for cell in cells.values())
    assert "pending" in cells["conclusion"]["source"]
    assert "Repair contract pending" in cells["status"]["source"]
    assert cells["results"]["source"].count("| Tune /") == 4
    for label, beta, pi in teaching._CONDITIONS:
        assert f"| Tune / {label} | {beta} / {pi:.3f} | Pending" in cells["results"]["source"]
    assert "attachments" not in cells["results"]
    assert "STM, FD and EWC" in cells["results"]["source"]
    for target in ("80% generic", "60% retained", "70% docking", "20 percentage points"):
        assert target in cells["intro"]["source"]
    assert _snapshot(root) == inputs


def test_refresh_keeps_unrelated_cells_exactly_and_managed_section_at_bottom(paths):
    root, note = paths
    teaching.publish(root, note)
    book, _ = _read(note)
    owner = dict(nbformat.v4.new_markdown_cell("New owner comment", id="later-owner-note"))
    book["cells"].insert(3, owner)
    book["cells"].append(dict(nbformat.v4.new_code_cell("1 + 1", id="later-code")))
    note.write_text(json.dumps(book))
    unrelated = [cell for cell in book["cells"] if teaching._TAG not in cell["metadata"]]
    teaching.publish(root, note)
    updated, cells = _read(note)
    assert updated["cells"][:-5] == unrelated
    assert len(cells) == 5
    published = note.read_bytes()
    teaching.publish(root, note)
    assert note.read_bytes() == published


@pytest.mark.parametrize("edit", ["source", "metadata", "attachment", "id"])
def test_manual_edit_preserves_original_and_returns_conflict_notebook(paths, edit):
    root, note = paths
    teaching.publish(root, note)
    book, _ = _read(note)
    cell = book["cells"][-2]
    if edit == "source":
        cell["source"] += "\nManual correction"
    elif edit == "metadata":
        cell["metadata"]["owner"] = "edited"
    elif edit == "attachment":
        cell["attachments"] = {"manual.txt": {"text/plain": "my note"}}
    else:
        cell["id"] = "owner-edited-id"
    note.write_text(json.dumps(book))
    before = note.read_bytes()
    output = teaching.publish(root, note)
    assert output != note and output.parent == note.parent
    assert "a-teaching-conflict" in output.name
    assert note.read_bytes() == before
    replacement, cells = _read(output)
    assert replacement["cells"][:2] == book["cells"][:2]
    assert len(cells) == 5


def test_removed_ownership_metadata_is_not_silently_overwritten(paths):
    root, note = paths
    teaching.publish(root, note)
    book, _ = _read(note)
    book["cells"][-1]["metadata"].pop(teaching._TAG)
    note.write_text(json.dumps(book))
    before = note.read_bytes()
    with pytest.raises(RuntimeError, match="ownership metadata"):
        teaching.publish(root, note)
    assert note.read_bytes() == before


def test_partial_histories_then_aggregates_are_used_without_duplication(paths):
    root, note = paths
    _seal(root, "a-teaching-development-0", dict(rows=[_row(initial_generic=.92)]))
    _seal(root, "a-teaching-development-2", dict(rows=[_row(2, generic_before=.91)]))
    _seal(root, "a-teaching-validation-0-0", dict(owner="near-left", rows=[_row()]))
    # A writer can leave incomplete summaries at either location.
    storage.write(root / "units" / "a-teaching-development-1" / "summary.json", {"rows": [_row(1)]})
    storage.write(root / "units" / ".pending-a-teaching-development-3" / "summary.json", {"rows": [_row(3)]})
    before = _snapshot(root)
    teaching.publish(root, note)
    _, cells = _read(note)
    result = cells["results"]["source"]
    assert "| Tune / A-C | 4 / 0.025 | Pending" in result
    assert "| Tune / A-CR | 4 / 0.005 | Pending" in result
    assert "25.0% / 70.0% / 65.0%" in result
    assert "| 87.5% | 75.0% | 0.8 |" in result
    assert "generic before docking 92.0%" in result
    assert "generic before docking 91.0%" in result
    assert "2400 accepted transitions / 2700 fresh intervals" in result
    assert "37.7 seconds teacher attention" in result
    assert "<details><summary>Timing, sample counts" in result
    assert "Fresh block 1 owner:** near-left" in result
    assert "| Fresh 1 / A0" in result and "| Fresh 2 /" not in result
    assert "Useful-reference verdict:** pending" in cells["conclusion"]["source"]
    assert _snapshot(root) == before
    png = base64.b64decode(cells["results"]["attachments"]["a-teaching.png"]["image/png"])
    picture = Image.open(BytesIO(png))
    assert picture.width >= 600 and picture.height >= 250
    assert picture.convert("L").getextrema()[0] < 100

    _seal(root, "a-teaching-development", dict(rows=[_row(v) for v in range(4)]))
    _seal(root, "a-teaching-validation-0", dict(owner="near-left", rows=[_row(), _row(3)]))
    teaching.publish(root, note)
    _, cells = _read(note)
    result = cells["results"]["source"]
    assert result.count("| Tune /") == 4 and "Pending |" not in result
    assert result.count("| Fresh 1 /") == 2
    assert "92.0%" not in result
    assert result.count("| History / condition") == 1
    assert "45.432198" not in result


@pytest.mark.parametrize("passed", [False, True])
def test_final_verdict_is_authoritative_without_significance_claims(paths, passed):
    root, note = paths
    storage.write(root / "status.json", dict(state="completed"))
    storage.write(root / "a-teaching-contract.json", dict(source="tune-00"))
    _seal(root, "a-teaching-selection", dict(selected_variant=3, qualified=False,
                                             message="Strongest remaining lead; qualification failed."))
    for index, owner in enumerate(("near-left", "far-right")):
        _seal(root, f"a-teaching-validation-{index}", dict(owner=owner, rows=[_row(), _row(3)]))
    _seal(root, "a-teaching-verdict", dict(passed=passed, selected_variant=3, blocks=2,
                                           message="Bounded investigation complete.",
                                           reasons=[] if passed else ["Generic competence below target."]))
    _seal(root, "a-teaching-diagnostics", dict(hypotheses={"Dilution": {"status": "inconclusive"}},
         correction_fit={"heldout_motor_error": .123456789, "unreported_array": [0] * 200},
         ranking={"message": "Critic ranking inconclusive."}, extra={"raw": "never print"}))
    before = _snapshot(root)
    teaching.publish(root, note)
    _, cells = _read(note)
    conclusion = cells["conclusion"]["source"]
    assert "Development nominee:** A-CR" in conclusion
    assert "qualification:** not met" in conclusion
    assert f"Useful-reference verdict:** {'passed' if passed else 'not met'}" in conclusion
    assert "Bounded investigation complete" in conclusion
    assert "Fresh blocks recorded in verdict:** 2" in conclusion
    assert "do not establish statistical significance" in conclusion
    assert "Phase 4 is not dispatched" in conclusion
    if not passed:
        assert "held for review" in conclusion
        assert "Generic competence below target" in conclusion
    assert "Dilution: inconclusive" in cells["diagnostics"]["source"]
    assert "0.1235" in cells["diagnostics"]["source"]
    assert "unreported_array" not in cells["diagnostics"]["source"]
    assert "never print" not in cells["diagnostics"]["source"]
    assert _snapshot(root) == before


def test_corrupt_sealed_summary_fails_without_touching_notebook_or_artifacts(paths):
    root, note = paths
    teaching.publish(root, note)
    _seal(root, "a-teaching-development-0", dict(rows=[_row()]))
    (root / "units" / "a-teaching-development-0" / "summary.json").write_text("{}")
    before, inputs = note.read_bytes(), _snapshot(root)
    with pytest.raises(RuntimeError, match="Unit checksum differs"):
        teaching.publish(root, note)
    assert note.read_bytes() == before and _snapshot(root) == inputs


def test_atomic_replace_failure_leaves_original_and_cleans_temp_file(paths, monkeypatch):
    root, note = paths
    before = note.read_bytes()

    def fail(*args):
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(teaching.report.os, "replace", fail)
    with pytest.raises(OSError, match="replacement failure"):
        teaching.publish(root, note)
    assert note.read_bytes() == before
    assert not list(note.parent.glob(".plan24-*.tmp"))


def test_rendering_does_not_mutate_rows():
    unit = dict(rows=[_row(3), _row()])
    before = copy.deepcopy(unit)
    teaching._results(unit, [unit, None])
    assert unit == before


def test_owner_settings_render_as_prose_and_optional_metrics_are_not_invented(paths):
    root, note = paths
    owner = dict(stop="far", passage="right", dock="near")
    row = dict(label="A-CR", variant=3, retained=0., generic=0., dock=0.)
    _seal(root, "a-teaching-validation-1-3", dict(owner=owner, rows=[row]))
    teaching.publish(root, note)
    _, cells = _read(note)
    result = cells["results"]["source"]
    assert "stop: far; passage: right; dock: near" in result
    assert "| Fresh 2 / A-CR | 4 / 0.005 | Not reported / Not reported / 0.0%" in result
    assert "| 0.0% | 0.0% | Not reported |" in result
    assert "generic before docking Not reported" in result
    assert "{'stop'" not in result


def test_aggregate_is_authoritative_even_if_old_partial_has_been_corrupted(paths):
    root, note = paths
    _seal(root, "a-teaching-development-0", dict(rows=[_row()]))
    (root / "units" / "a-teaching-development-0" / "summary.json").write_text("{}")
    _seal(root, "a-teaching-development", dict(rows=[_row(variant) for variant in range(4)]))
    teaching.publish(root, note)
    _, cells = _read(note)
    assert cells["results"]["source"].count("| Tune /") == 4
    assert "Pending |" not in cells["results"]["source"]


def test_inconsistent_partial_owners_fail_without_publication(paths):
    root, note = paths
    _seal(root, "a-teaching-validation-0-0", dict(owner="near-left", rows=[_row()]))
    _seal(root, "a-teaching-validation-0-3", dict(owner="far-right", rows=[_row(3)]))
    before = note.read_bytes()
    with pytest.raises(ValueError, match="inconsistent partial owners"):
        teaching.publish(root, note)
    assert note.read_bytes() == before


def test_unsupported_summary_schema_does_not_replace_notebook(paths):
    root, note = paths
    _seal(root, "a-teaching-development", dict(schema_version=2, rows=[]))
    before = note.read_bytes()
    with pytest.raises(ValueError, match="incompatible summary schema"):
        teaching.publish(root, note)
    assert note.read_bytes() == before
