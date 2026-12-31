import json

import nbformat
import numpy as np
import pytest

from mathematical_art import gain_report as report
from mathematical_art.campaign_state import digest
from src.artifacts import _atomic_write_json


def _save(root, file, **arrays):
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def _sample(root):
    _atomic_write_json(root / "progress.json", {"stage": "6G", "state": "complete", "elapsed_seconds": 72,
                                               "planned": {"fresh": 4}, "completed": {"fresh": 4},
                                               "warning": "Example warning"})
    _atomic_write_json(root / "selection.json", {"fixed_pi": .05, "ema_half_life": 16, "kalman_eta": .001})
    _atomic_write_json(root / "schedules.json", {"line": {"16": [.6, 1, 1.3]}})
    metrics = np.ones((4, 7, 4))
    metrics[:, 6, 0] = .5
    metrics[:, 3, 2] = [.9, .7, np.nan, .8]
    _save(root, "pilot.npz", regimes=["reversing_line"] * 4, metrics=metrics, post_warm_metrics=metrics,
          coverage=np.ones_like(metrics) * .75)
    for m in (16, 32, 48, 64):
        ids = np.array([12, 10, 13, 11] if m in (16, 48) else [10, 11, 12, 13])
        base = ids - 9. + (32 - m) / 20
        k = 7 if m == 32 else 4
        kl = np.broadcast_to(base[:, None, None], (len(ids), k, 6)).copy()
        kl[:, 3] -= .8
        kl[:, 2] += .8
        times = m * np.broadcast_to(np.arange(1., k + 1), (len(ids), k))
        fields = {"regime": "line", "m": m, "replica": ids, "kl": kl, "learn_seconds": times}
        if m == 32:
            game = np.zeros((4, k, 2, 2))
            game[..., 0] = -2
            game[:, 3, 1, 1] = 1
            _save(root, "fresh/line.npz", **fields, fisher_error=2 * kl, bank_kl=3 * kl,
                  gain_eigs=np.zeros((*kl.shape, 2)), game=game, game_ticks=[0, 6], seconds=10, game_seconds=5)
        else:
            _save(root, f"budget/{m}.npz", **fields)


def test_report_paired_equivalence_and_notebook_preservation(tmp_path):
    root = tmp_path / "run"
    _sample(root)
    notebook = tmp_path / "results.ipynb"
    original = nbformat.v4.new_markdown_cell("User art note", id="owner", metadata={"keep": True})
    historical = nbformat.v4.new_markdown_cell("The optional matrix-gain pilot was not run.", id="p25-conclusion")
    historical.metadata["plan25_signature"] = digest([historical.source, {}])
    nbformat.write(nbformat.v4.new_notebook(cells=[original, historical]), notebook)
    assert report.publish(root, notebook) == notebook
    detail = json.loads((root / report.SUMMARY).read_bytes())
    pilot = detail["pilot"]
    assert pilot["post_warmup"]["line"]["exact"]["F-G"]["ci95"] == [.5, .5]
    assert pilot["whole_path"]["line"]["alignment"]["discrepancy"]["D"]["tick_coverage"] == .75
    assert pilot["whole_path"]["line"]["alignment"]["discrepancy"]["D"]["coverage"] == .75
    fresh = detail["fresh"]["line"]
    assert fresh["kl"]["paired"]["D-B"]["ci95"] == pytest.approx([-.8, -.8])
    assert not fresh["kl"]["paired"]["D-B"]["nominal"]
    assert fresh["bank_kl"]["paired"]["D-B"]["nominal"]
    assert fresh["game_returns"]["paired_by_tick"]["6"]["D-B"]["mean"] == 0
    assert fresh["game_crossings"]["paired_by_tick"]["6"]["D-B"]["mean"] == 1
    assert detail["block_seconds"]["fresh"] == {"seconds": 10, "game_seconds": 5}
    effects = detail["equivalence"]["line"]["arms"]
    assert effects["A"]["online_savings_ci95"] == [0, 0]
    assert effects["D"]["online_savings_ci95"] == [.5, .5]
    assert effects["D"]["matched_learning_time_ratio"] == 2
    assert effects["D"]["total_savings"] == pytest.approx(96 / (512 + 192))
    assert effects["D"]["unresolved_fraction"] == 0
    assert effects["C"]["online_savings"] == -.5
    first = nbformat.read(notebook, as_version=4)
    assert first.cells[0] == original
    assert "original film release" in first.cells[1].source
    assert "Example warning" in "\n".join(cell.source for cell in first.cells)
    encoded = notebook.read_bytes()
    assert report.publish(root, notebook) == notebook
    assert notebook.read_bytes() == encoded


@pytest.mark.parametrize(("risks", "status", "first", "m_eq"), [
    ([1, .8, .6], "interpolated", 48, 40),
    ([1, .7, .6], "exact", 32, 32),
    ([.6, .5, .4], "below_grid", 16, None),
    ([1, .9, .8], "not_reached", None, None),
    ([1, .5, .8], "ambiguous", 32, None),
    ([1, .7, .7], "ambiguous", 32, None),
    ([.9, 1, .6], "ambiguous", 48, None),
])
def test_crossing_categories_do_not_extrapolate(risks, status, first, m_eq):
    result = report._crossing(np.array([16, 32, 48]), np.array(risks), .7)
    assert result["status"] == status
    assert result["first_tested_m"] == first
    if m_eq is None:
        assert result["m_eq"] is None
    else:
        assert result["m_eq"] == pytest.approx(m_eq)


def test_unresolved_replicates_count_in_equivalence(tmp_path):
    root = tmp_path / "run"
    _sample(root)
    for m in (16, 48, 64):
        file = root / f"budget/{m}.npz"
        with np.load(file) as raw:
            arrays = dict(raw)
        # D straddles the target strongly enough that some paired resamples
        # never reach it and others already beat it at the smallest budget.
        arrays["kl"][:, 3] += np.where(arrays["replica"][:, None] < 12, -4, 4)
        np.savez(file, **arrays)
    fresh, _ = report._panel(root / "fresh", fresh=True)
    budgets, _ = report._panel(root / "budget", fresh=False)
    result = report._equivalence(fresh, budgets)["line"]["arms"]["D"]
    assert result["unresolved_fraction"] > .05
    assert sum(result["bootstrap_status_fractions"].values()) == pytest.approx(1)
    assert result["online_savings_ci95"] == [None, 1.]


def test_partial_pairing_and_conflicting_32_reuse(tmp_path):
    _sample(tmp_path)
    fresh, _ = report._panel(tmp_path / "fresh", fresh=True)
    budgets, _ = report._panel(tmp_path / "budget", fresh=False)
    del budgets["line", 16]["10"]
    result = report._equivalence(fresh, budgets)["line"]
    assert result["n"] == 3
    assert result["available_replicas"]["32"] == 4
    budgets["line", 32] = {"10": {"kl": np.zeros((4, 6))}}
    with pytest.raises(ValueError, match="must reuse the fresh"):
        report._equivalence(fresh, budgets)


def test_profile_timing_fills_missing_learning_seconds(tmp_path):
    _sample(tmp_path)
    fresh, _ = report._panel(tmp_path / "fresh", fresh=True)
    budgets, _ = report._panel(tmp_path / "budget", fresh=False)
    timing = {"model": "isolated CPU run", "per_replica_seconds": {"line": {
        "32": {"A": 1., "B": 1.1, "C": 1.3, "D": 1.6}, "16": {"D": 1.2}}}}
    measured = report._fresh(fresh, timing)["line"]["timing_at_32"]["D"]
    assert measured == {"seconds_per_replica": 128., "ratio_to_A": 4., "source": "paired run"}
    for rows in (*fresh.values(), *budgets.values()):
        for row in rows.values():
            del row["learn_seconds"]
    fallback = report._fresh(fresh, timing)["line"]["timing_at_32"]["D"]
    assert fallback == {"seconds_per_replica": 1.6, "ratio_to_A": 1.6, "source": "isolated profile"}
    eq = report._equivalence(fresh, budgets, timing)["line"]["arms"]["D"]
    assert eq["matched_learning_seconds"] == 1.2
    assert eq["matched_learning_time_ratio"] == 1.2
    assert eq["timing_source"] == "isolated profile"


def test_preserves_manual_cells_and_recovers_atomic_publication(tmp_path, monkeypatch):
    root = tmp_path / "run"
    notebook = tmp_path / "results.ipynb"
    assert report.publish(root, notebook) == notebook
    before = notebook.read_bytes()
    _atomic_write_json(root / "progress.json", {"stage": "6B", "elapsed_seconds": 360})
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise KeyboardInterrupt
        patch.setattr("src.artifacts.os.replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            report.publish(root, notebook)
    assert notebook.read_bytes() == before
    assert not list(root.glob("*.tmp"))
    replace = report.os.replace
    with monkeypatch.context() as patch:
        def interrupt_notebook(source, destination):
            if destination == notebook:
                raise KeyboardInterrupt
            replace(source, destination)
        patch.setattr("src.artifacts.os.replace", interrupt_notebook)
        with pytest.raises(KeyboardInterrupt):
            report.publish(root, notebook)
    assert notebook.read_bytes() == before
    assert json.loads((root / report.SUMMARY).read_bytes())["progress"]["stage"] == "6B"
    assert not list(tmp_path.glob("*.tmp"))
    book = nbformat.read(notebook, as_version=4)
    book.cells[0].source += "\n\nOwner text."
    nbformat.write(book, notebook)
    edited = notebook.read_bytes()
    latest = report.publish(root, notebook)
    assert latest.name == "results_phase6_live.ipynb"
    assert notebook.read_bytes() == edited
    _atomic_write_json(root / "progress.json", {"stage": "6C", "elapsed_seconds": 480})
    assert report.publish(root, notebook) == latest
    assert "6C" in nbformat.read(latest, as_version=4).cells[0].source


def test_sealed_scientific_artifacts_remain_unchanged(tmp_path):
    root = tmp_path / "run"
    _atomic_write_json(root / "COMPLETED", {})
    output = report.publish(root, tmp_path / "report.ipynb")
    assert output.is_file()
    assert not (root / report.SUMMARY).exists()
