"""A development repair cannot interrupt a running or paused panel."""

import fcntl
from pathlib import Path

import pytest

from numerical_experiment.picar_benchmark import campaign, storage
from numerical_experiment.picar_benchmark import a_teaching_repair as repair


def row(variant, generic=.9, retained=.7, dock=.8, initial=.0, **extra):
    return dict(variant=variant, label=repair.CONDITIONS[variant].label,
                generic=generic, retained=retained, dock=dock, initial=initial,
                operational=True, provenance_ok=True, seconds=10., attention=600, **extra)


def panel(tmp_path, state="running", completed=False):
    source, root = tmp_path / "panel", tmp_path / "repair"
    source.mkdir()
    root.mkdir()
    (source / ".run.lock").touch()
    storage.write(source / "status.json", dict(state=state))
    if completed:
        with storage.unit(source, "phase3-screen") as pending:
            storage.write(pending / "summary.json", dict(valid_blocks=6))
    return source, root


def test_retention_wins_over_a_destructive_personalization_lead():
    selected = repair.choose([row(0), row(1, generic=.1, retained=1.), row(2, retained=.65)])
    assert selected["selected_variant"] == 2 and selected["qualified"]


def test_failed_retention_is_flagged_but_bounded_validation_can_continue():
    selected = repair.choose([row(0), row(1, generic=.3), row(3, generic=.5)])
    assert selected["selected_variant"] == 3 and not selected["qualified"]
    assert "No repair passed" in selected["message"]


def test_one_extra_success_is_not_a_useful_reference_gate():
    blocks = [dict(rows=[row(0), row(1, generic=1/24, retained=1/24, dock=0.)]) for _ in range(2)]
    verdict = repair.qualification(blocks, 1)
    assert not verdict["passed"] and not verdict["phase4"]
    assert any("generic" in reason for reason in verdict["reasons"])


def test_gate_requires_both_owners_and_nondefault_gain():
    blocks = [dict(rows=[row(0), row(1)]), dict(rows=[row(0), row(1, initial=.8)])]
    assert repair.qualification(blocks, 1)["passed"]
    assert not repair.qualification(blocks[:1], 1)["passed"]
    blocks[0]["rows"][1]["initial"] = .6
    assert not repair.qualification(blocks, 1)["passed"]


def test_no_operational_candidate_is_explicit():
    values = [row(0), {**row(1), "operational": False}]
    assert repair.choose(values)["selected_variant"] is None
    assert not repair.qualification([], None)["passed"]


@pytest.mark.parametrize("state", ["paused", "error", "held"])
def test_panel_pause_or_failure_never_starts_learning(tmp_path, state):
    source, root = panel(tmp_path, state)
    with pytest.raises(campaign.Paused):
        with repair.reserve_after_panel(source, root, wait=True):
            pytest.fail("must not start")


def test_running_writer_blocks_repair_without_wait_flag(tmp_path):
    source, root = panel(tmp_path)
    with (source / ".run.lock").open("r+b") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        with pytest.raises(campaign.Held, match="panel still owns"):
            with repair.reserve_after_panel(source, root, wait=False):
                pytest.fail("must not start")


def test_lost_running_writer_requires_panel_resume(tmp_path):
    source, root = panel(tmp_path)
    with pytest.raises(campaign.Paused, match="no writer"):
        with repair.reserve_after_panel(source, root, wait=True):
            pytest.fail("must not start")


def test_completed_panel_is_exclusively_reserved_during_repair(tmp_path):
    source, root = panel(tmp_path, "held", completed=True)
    with repair.reserve_after_panel(source, root, wait=True):
        with pytest.raises(RuntimeError, match="writer"):
            with storage.locked(source):
                pytest.fail("must not share timing window")
    with storage.locked(source):
        pass


@pytest.mark.parametrize("which", ["source", "repair"])
def test_explicit_stop_keeps_repair_paused_even_after_panel_completion(tmp_path, which):
    source, root = panel(tmp_path, "completed", completed=True)
    storage.write((source if which == "source" else root) / "STOP", {})
    with pytest.raises(campaign.Paused):
        with repair.reserve_after_panel(source, root, wait=True):
            pytest.fail("must not start")


def test_new_files_do_not_enter_original_phase3_fingerprint():
    here = Path(repair.__file__).parent
    assert all(not p.name.startswith("a_teaching_") for p in here.glob("phase3_*.py"))


def test_completed_summary_cannot_be_replaced(tmp_path):
    class C:
        root = tmp_path
        def status(self, **kwargs):
            pass
    c = C()
    repair.seal(c, "example", {"value": 1})
    assert repair.seal(c, "example", {"value": 1}) == {"value": 1}
    with pytest.raises(RuntimeError, match="Completed summary differs"):
        repair.seal(c, "example", {"value": 2})


def test_status_does_not_hide_a_resumed_queue_behind_an_old_pause(tmp_path):
    storage.write(tmp_path / "status.json", dict(state="paused", updated_at="2026-12-28T00:00:00+00:00"))
    storage.write(tmp_path / "queue.json", dict(state="queued", updated_at="2026-12-29T00:00:00+00:00"))
    assert repair.latest_status(tmp_path)["state"] == "queued"
    storage.write(tmp_path / "status.json", dict(state="running", updated_at="2026-12-29T01:00:00+00:00"))
    assert repair.latest_status(tmp_path)["state"] == "running"
