import copy

import nbformat
import pytest

from numerical_experiment.picar_benchmark import report, storage


def _seal(root, key, summary):
    root.mkdir(parents=True, exist_ok=True)
    with storage.unit(root, key) as pending:
        storage.write(pending / "summary.json", summary)


def _runtime():
    return dict(ticks=1000, p99_s=.2, late=0, expiry=0, invalid=0)


def _profile(message):
    check = dict(ball_retained=.8, dock_final=.75, passed=True)
    return dict(passed=True, message=message, forecast_hours=2.,
                methods={arm: dict(cost=_runtime()) for arm in "ABCDE"},
                matched_e=check, opposed_e=check)


def _history(*, audit=None):
    result = dict(outcomes=dict(short=dict(initial_ball=.25, ball_before=.75, ball=.625, dock=.8, old=.875,
                                          stats=dict(fd_fits=12, ewc_fits=8,
                                                     residual_labels={"sampled": 100, "teacher": 20},
                                                     last_fit={"large_diagnostic": list(range(100))}))),
                  cost=dict(**_runtime(), wall_s=31.5, acquired=1500,
                            training_runtime=_runtime(), evaluation_runtime=_runtime()))
    if audit is not None:
        result["audit"] = audit
    return result


def _verdict(passed, selected=1):
    rows = [dict(variant=variant, backup="actor_mean" if variant else "sampled", cadence=4,
                 initial=.25, acquisition=.75 if variant else .375, retained=.625 if variant else .25,
                 dock=.8, generic_initial=22 / 24, generic_after=.875, operational=True,
                 provenance_ok=True, fd_hits=12, ewc_hits=8, seconds=31.5) for variant in (0, 1)]
    return dict(passed=passed, selected_variant=selected if passed else None,
                message="Bounded repair KPIs passed." if passed else "Neither backup met all repair KPIs.",
                rows=rows)


@pytest.fixture
def repair_paths(tmp_path):
    root, previous = tmp_path / "a-repair", tmp_path / "phase3-screen-v4"
    root.mkdir()
    storage.write(root / "status.json", dict(run_id="plan24-a-repair", phase="3A", state="running",
                                             updated_at="2026-12-29T12:00:00+00:00"))
    storage.write(root / "repair-contract.json", dict(a_repair=True, phase3_profile_root=str(previous),
                    parent=str(tmp_path / "foundation"), incumbent_confirmation=str(tmp_path / "confirmation"),
                    teaching_root=str(tmp_path / "teaching"), a_after_issue_root=str(tmp_path / "timing"),
                    dock_repair_root=str(tmp_path / "docking")))
    _seal(previous, "phase3-profile-gate", _profile("Matched E checks passed."))
    old_tuning = dict(passed=False, rows=[dict(variant=v, initial=0., retained=0., operational=True)
                                        for v in (0, 1)])
    _seal(previous, "phase3-a-informativeness", old_tuning)
    _seal(root, "phase3-a-informativeness", old_tuning)
    return root, previous, tmp_path / "report.ipynb"


def _publish(root, output):
    assert report.publish(root, output) == output
    book = nbformat.read(output, as_version=4)
    nbformat.validate(book)
    assert all(cell.cell_type == "markdown" for cell in book.cells)
    return {cell.metadata["plan24_live"]["section"]: cell.source for cell in book.cells
            if "plan24_live" in cell.metadata}


def _snapshot(*roots):
    return {path: path.read_bytes() for root in roots for path in root.rglob("*") if path.is_file()}


def test_pending_repair_names_both_backups_and_previous_acceptance(repair_paths):
    root, previous, output = repair_paths
    before = _snapshot(root, previous)
    cells = _publish(root, output)
    phase, repair = cells["phase3"], cells["phase3-a-repair"]

    assert "Previous profile: prior E+BCD acceptance only" in phase
    assert "Matched E checks passed." in phase
    assert "do not qualify repaired A" in phase
    assert "| A |" not in phase
    assert "Incumbent tuning" not in phase and "A cadence" not in phase
    assert "**A-repair verdict:** pending" in repair
    assert "**Completed calibration histories:** 0/2" in repair
    assert "Earlier A tuning held" in repair
    assert repair.count("Exact sampled residual matched to execution") == 2
    assert "Unchanged sampled TD backup" in repair
    assert "Actor-mean target-only backup" in repair
    assert repair.count("Every 4 intervals") == 2
    assert "explicitly constructed supervisor residual" in repair
    assert "follows the learned mean, not a fixed zero residual" in repair
    assert "Likelihood variances, FD and EWC are unchanged" in repair
    assert "six-block screen remains gated" in repair
    assert "Chosen TD backup" not in repair
    assert "actor_mean" not in repair
    assert "| TD backup | Ball initial" not in repair
    assert list(cells).index("phase3-a-repair") == list(cells).index("phase3") + 1
    assert _snapshot(root, previous) == before


@pytest.mark.parametrize("audit, generic, provenance", [
    (None, "Not reported / 87.5%", "Not reported"),
    ({"generic_initial": .9, "provenance_ok": True}, "90.0% / 87.5%", "passed"),
    ({"generic_initial": 0., "provenance_ok": False}, "0.0% / 87.5%", "not met"),
])
def test_completed_tuning_histories_show_interim_rows_without_requiring_audit(
        repair_paths, audit, generic, provenance):
    root, previous, output = repair_paths
    _seal(root, "p3-tune-00-A-v0-result", _history(audit=audit))
    _seal(root, "p3-a-repair-00-A-v1-result", _history())
    before = _snapshot(root, previous)
    cells = _publish(root, output)
    repair = cells["phase3-a-repair"]

    assert "**Completed calibration histories:** 1/2" in repair
    assert "**A-repair verdict:** pending" in repair
    assert (f"| Unchanged sampled TD backup | 25.0% / 75.0% / 62.5% | 80.0% | {generic} | "
            f"passed / {provenance} | 12 / 8 | 31.5 |") in repair
    assert "| Actor-mean target-only backup | 25.0%" not in repair
    assert "residual_labels" not in repair and "last_fit" not in repair
    assert "large_diagnostic" not in repair
    assert "Previous profile: prior E+BCD acceptance only" in cells["phase3"]
    assert _snapshot(root, previous) == before


def test_two_completed_histories_still_need_the_sealed_verdict(repair_paths):
    root, _, output = repair_paths
    for variant in (0, 1):
        _seal(root, f"p3-tune-00-A-v{variant}-result", _history())
    cells = _publish(root, output)
    repair = cells["phase3-a-repair"]
    assert "**Completed calibration histories:** 2/2" in repair
    assert "**A-repair verdict:** pending" in repair
    assert "| Actor-mean target-only backup | 25.0% / 75.0% / 62.5%" in repair
    assert "Repaired A TD backup" not in cells["phase3"]


@pytest.mark.parametrize("runtime", ["training_runtime", "evaluation_runtime"])
@pytest.mark.parametrize("failure", [dict(p99_s=1.), dict(late=11), dict(expiry=11), dict(invalid=1)])
def test_interim_timing_checks_both_runtime_partitions(runtime, failure):
    history = _history()
    history["cost"][runtime].update(failure)
    before = copy.deepcopy(history)
    row = report._a_repair_row(history, 1)
    assert row["operational"] is False
    assert row["backup"] == "actor_mean" and row["cadence"] == 4
    assert history == before


def test_interim_pooled_timing_is_supported_without_inventing_audit():
    history = _history()
    for key in ("training_runtime", "evaluation_runtime"):
        history["cost"].pop(key)
    history["cost"]["late"] = 10
    row = report._a_repair_row(history, 0)
    assert row["operational"] is True
    assert row["generic_initial"] is None and row["provenance_ok"] is None
    assert row["backup"] == "sampled" and row["cadence"] == 4


@pytest.mark.parametrize("passed, selected", [(False, 1), (True, 0), (True, 1)])
def test_sealed_verdict_is_authoritative_and_keeps_inputs_immutable(repair_paths, passed, selected):
    root, previous, output = repair_paths
    verdict = _verdict(passed, selected)
    _seal(root, "a-repair-verdict", verdict)
    _seal(root, "p3-tune-00-A-v0-result", {"not": "read after verdict"})
    before = _snapshot(root, previous)
    cells = _publish(root, output)
    phase, repair = cells["phase3"], cells["phase3-a-repair"]

    assert "25.0% / 75.0% / 62.5%" in repair
    assert "25.0% / 37.5% / 25.0%" in repair
    assert "91.7% / 87.5% | passed / passed | 12 / 8 | 31.5" in repair
    assert "Incumbent tuning" not in phase and "A cadence" not in phase
    assert "Previous profile: prior E+BCD acceptance only" in phase
    assert verdict["message"] in repair
    if passed:
        label = "Actor-mean target-only backup" if selected else "Unchanged sampled TD backup"
        assert "**A-repair verdict:** passed" in repair
        assert f"**Chosen TD backup:** {label}" in repair
        assert f"**Repaired A TD backup:** {label}; update cadence: every 4 intervals" in phase
        assert "Automatic Phase 3 continuation requires" in repair
        assert "**Completed paired blocks:**" not in phase
    else:
        assert "**A-repair verdict:** held (not passed)" in repair
        assert "six-block screen remains held" in repair
        assert "Chosen TD backup" not in repair and "Repaired A TD backup" not in phase
    assert _snapshot(root, previous) == before


@pytest.mark.parametrize("passed", [False, True])
def test_current_profile_replaces_prior_acceptance_only_after_repair_passes(repair_paths, passed):
    root, _, output = repair_paths
    _seal(root, "a-repair-verdict", _verdict(passed))
    _seal(root, "phase3-profile-gate", _profile("Current repaired profile passed."))
    cells = _publish(root, output)
    phase = cells["phase3"]
    if passed:
        assert "**Profile:** Current repaired profile passed." in phase
        assert "Previous profile" not in phase
        assert "| A |" in phase
        assert "B-E retain their previous acceptance receipts" in phase
        assert "A\u2013D are reused" not in phase
    else:
        assert "Previous profile: prior E+BCD acceptance only" in phase
        assert "Current repaired profile passed." not in phase
        assert "| A |" not in phase


def test_final_phase3_section_identifies_chosen_backup(repair_paths):
    root, _, output = repair_paths
    _seal(root, "a-repair-verdict", _verdict(True))
    _seal(root, "phase3-profile-gate", _profile("Current repaired profile passed."))
    _seal(root, "phase3-screen", dict(valid_blocks=6, nominee="E",
              arms={arm: dict(ball=.8, dock=.75, eligible=True) for arm in "ABCDE"}))
    phase = _publish(root, output)["phase3"]
    assert "**Repaired A TD backup:** Actor-mean target-only backup" in phase
    assert "**Completed paired blocks:** 6" in phase
    assert "**Development nominee:** E" in phase
    assert "Phase 4 was not dispatched" in phase


def test_refresh_updates_the_same_managed_repair_section(repair_paths):
    root, _, output = repair_paths
    _publish(root, output)
    book = nbformat.read(output, as_version=4)
    note = nbformat.v4.new_markdown_cell("Owner's note", id="owner-note")
    book.cells.append(note)
    nbformat.write(book, output)

    _seal(root, "p3-tune-00-A-v0-result", _history())
    cells = _publish(root, output)
    assert "**Completed calibration histories:** 1/2" in cells["phase3-a-repair"]
    _seal(root, "a-repair-verdict", _verdict(True))
    _seal(root, "phase3-profile-gate", _profile("Current repaired profile passed."))
    cells = _publish(root, output)
    assert "**A-repair verdict:** passed" in cells["phase3-a-repair"]
    assert "Previous profile" not in cells["phase3"]
    book = nbformat.read(output, as_version=4)
    assert sum(cell.id == "plan24-phase3-a-repair" for cell in book.cells) == 1
    assert book.cells[-1] == note


@pytest.mark.parametrize("key, summary", [
    ("a-repair-verdict", _verdict(True)),
    ("p3-tune-00-A-v0-result", _history()),
])
def test_corrupt_repair_units_fail_without_repairing_inputs_or_replacing_notebook(repair_paths, key, summary):
    root, previous, output = repair_paths
    _publish(root, output)
    published = output.read_bytes()
    _seal(root, key, summary)
    path = root / "units" / key / "summary.json"
    path.write_text("{}")
    before = _snapshot(root, previous)
    with pytest.raises(RuntimeError, match="Unit checksum differs"):
        report.publish(root, output)
    assert _snapshot(root, previous) == before
    assert output.read_bytes() == published


def test_non_repair_root_keeps_original_profile_and_cadence_reporting(repair_paths):
    root, previous, output = repair_paths
    contract = storage.read(root / "repair-contract.json")
    contract.pop("a_repair")
    contract["phase3_baseline"] = str(previous)
    storage.write(root / "repair-contract.json", contract)
    cells = _publish(root, output)
    phase = cells["phase3"]
    assert "**Profile:** Matched E checks passed." in phase
    assert "| A |" in phase
    assert "A cadence" in phase
    assert "| Every 1 interval(s) |" in phase and "| Every 4 interval(s) |" in phase
    assert "No cadence met both retained lift and timing. Screen held." in phase
    assert "phase3-a-repair" not in cells and "Previous profile" not in phase


def test_rendering_does_not_mutate_verdict_or_rows():
    verdict = _verdict(True)
    verdict["rows"].reverse()
    before = copy.deepcopy(verdict)
    text, attachments = report._phase3_a_repair({"state": "running"}, verdict, [])
    report._phase3_results(_profile("Passed"), None, a_repair=verdict)
    assert verdict == before
    assert text.index("| Unchanged sampled TD backup | 25.0%") < text.index(
        "| Actor-mean target-only backup | 25.0%")
    assert not attachments
