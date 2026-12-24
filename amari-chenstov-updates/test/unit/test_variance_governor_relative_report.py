import base64
from contextlib import contextmanager
from copy import deepcopy

import nbformat
import pytest

from mnist_experiment.variance_governor_relative import report


def record(policy, *, replica=0, partition="confirmation", horizon=3, rho=None, risk=None, fits=None):
    return dict(policy=policy, rho=rho, c_s=1.0, N=horizon, replica=replica, partition=partition,
                plan_hash=f"stream-{replica}", fits=fits or [], metrics=[
                    dict(n=i, novel_mse=y, base_mse=1.0, observations=3 * i, learning_seconds=5 * i)
                    for i, y in enumerate(risk or [4, 3, 2, 1])])


def comparison(*, n=4, invalid=1):
    return dict(n_pairs=n, auc_gain=dict(mean=.23, ci=[.17, .29], bootstrap_ci=[.19, .28], favorable_replicas=n),
        old_average_rms_gap=dict(mean=.03, ci=[.01, .05]), old_endpoint_rms_gap=dict(mean=-.02, ci=[-.05, .01]),
        paired_curves=dict(n=[0, 1, 2, 3], parent=dict(novel_mse=[4, 2, .9, 1], base_mse=[1]*4),
                           treatment=dict(novel_mse=[4, 1, .9, .8], base_mse=[1]*4)),
        efficiency=dict(n_pairs=n, qualified_saving=True, retention_within_working_tolerance=True,
            equal_budget_online_time_ratio=1.3,
            point=dict(status="valid", n_reference=100, matching_budget=1.5, target_mse=1, useful_target=True,
                reference_self_crossing=dict(status="valid", matching_budget=2.5), incremental_grids_saved=1,
                parent_observations=9, treatment_observations=4.5, f=.25, q=.8, S=.3125,
                matched_old_rms_gap=.02, parent_learning_seconds=15, treatment_learning_seconds=12,
                downward_crossings=[1.5], parent_improvement_fraction=.75),
            bootstrap=dict(draws=2000, invalid=invalid, multiple_crossing_draws=5, ci=dict(
                matching_budget=[1.4321, 1.987], matched_old_rms_gap=[.0123, .0456]))))


def source(cells, name):
    return next(cell.source for cell in cells if cell.id == report.PREFIX + name)


def test_publish_preserves_history_and_refreshes_only_fix2(tmp_path):
    path = tmp_path / "plan20_results.ipynb"
    original = nbformat.v4.new_code_cell("raise RuntimeError('never execute me')", id="original-abc", execution_count=2,
        outputs=[nbformat.v4.new_output("stream", text="saved output\n", name="stdout")])
    fix1 = nbformat.v4.new_markdown_cell("# Fix 1", id="plan20-fix1-stm-spectral-progress",
        metadata={"plan20_fix1_stm_spectral": True, "tags": ["Fix1"]})
    tail = nbformat.v4.new_markdown_cell("Author notes", id="user-notes")
    historical = [original, fix1, tail]
    nbformat.write(nbformat.v4.new_notebook(cells=historical, metadata={"custom": {"keep": True}}), path)

    class Store:
        root = tmp_path / "read-only run location"
        sizes = []

        @contextmanager
        def reserve(self, size):
            self.sizes.append(size)
            yield

    store = Store()
    snapshot = dict(protocol=report.PROTOCOL, progress=dict(status="running", stage="2A", charged_hours=.2))
    assert report.publish(snapshot, path, store) == {"notebook": str(path), "protocol": report.PROTOCOL}
    snapshot["progress"].update(stage="2B", warnings=["Fidelity pending"])
    report.publish(snapshot, path, store)
    result = nbformat.read(path, as_version=4)
    assert result.metadata.custom == {"keep": True}
    assert [c for c in result.cells if not report.owned(c)] == historical
    assert result.cells[0].id == report.PREFIX + "progress"
    assert result.cells[1:4] == historical
    assert len({c.id for c in result.cells}) == len(result.cells)
    assert "2B" in result.cells[0].source and "Fidelity pending" in result.cells[0].source
    assert "read-only%20run%20location/" in source(result.cells, "artifacts")
    assert all(c.cell_type == "markdown" for c in result.cells if report.owned(c))
    assert store.sizes[-1] == path.stat().st_size and not store.root.exists()
    assert list(tmp_path.iterdir()) == [path]


def test_failed_replace_keeps_previous_notebook_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "results.ipynb"
    report.publish({}, path)
    previous = path.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated failure")

    monkeypatch.setattr(report.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated failure"):
        report.publish({"progress": {"stage": "different stage"}}, path)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_development_is_horizon_matched_and_never_pools_prefixes():
    parent = record("F", partition="development", risk=[9, 8, 6, 0])
    screen = record(report.RELATIVE, partition="development", horizon=2, rho=.2, risk=[9, 7, 5],
                    fits=[{"governor_stm_selected": 8}])
    full = record(report.RELATIVE, partition="development", rho=.2, risk=[9, 7, 5, 1],
                  fits=[{"governor_stm_selected": 0}])
    wrong_plan = deepcopy(screen)
    wrong_plan.update(rho=.5, plan_hash="different data")
    cells = report.build_cells(dict(records=[parent, screen, full, wrong_plan],
        selection=dict(rho=.2, finalists=[dict(rho=.2), dict(rho=.5)], retention_matched=False)))
    development = source(cells, "development")
    assert "finalists: 0.2, 0.5; retention: mismatch" in development
    assert "| Relative G (rho=0.2) | 2 | 1 | 6 | 1 (1) | 0 / 0 | 100 | 10 |" in development
    assert "| Relative G (rho=0.2) | 3 | 1 | 4.333 | 0.3333 (1) | 0 / 0 | 0 | 15 |" in development
    assert "| Relative G (rho=0.5) | 2 | 1 | 6 | unavailable (0) |" in development


def test_fresh_render_uses_scalar_health_and_keeps_archive_separate():
    sample = dict(governor_stm_selected=8, governor_frozen_variance=.2, governor_all_open_variance=.18,
        governor_variance=.18, governor_ceiling=.2, governor_safety=1, governor_nonpositive_spread=True,
        governor_tie_at_cutoff=True, governor_strict_stm_selected=4, governor_basis_seconds=.01,
        governor_forecast_seconds=.05, governor_stm_motion=.02, governor_factor_b_motion=.02,
        stm_effective_dimension=7.8)
    paths = [record(p, fits=[sample] if p == report.RELATIVE else []) for p in report.POLICIES]
    paths[-1].update(rho=.2, stm_output_exposure=[1, 2, 3, 4, 5, 6, 7, 8, 9], first_stm_b_update=0)
    paths.append(record("Absolute G", fits=[dict(sample, governor_stm_selected=0)]))
    snapshot = dict(records=paths, historical=dict(source="cache/fix1", pairs=4, gain=dict(mean=.00729),
        frozen_percent=99.29, infeasible_percent=99.93),
        analysis=dict(comparisons={"F->Relative G": comparison(invalid=1)}, partial=True),
        audits=[dict(n=2, rho=.2, selected_k=8, draws=16, seconds=1.5, fits=[dict(k=8,
            forecast_variance=.18, actual_variance=.19, linearized_fit_variance=.2,
            forecast_delta=.01, actual_delta=.02, paired_delta_interval=[-.01, .03])])])
    before = deepcopy(snapshot)
    cells = report.build_cells(snapshot)
    assert snapshot == before
    for name in ("fresh-curves", "health-figure", "sample-curves"):
        cell = next(c for c in cells if c.id == report.PREFIX + name)
        assert base64.b64decode(cell.attachments[name + ".png"]["image/png"]).startswith(b"\x89PNG\r\n\x1a\n")
    assert "Common complete five-policy blocks: 1" in source(cells, "fresh-curves")
    settings = source(cells, "settings")
    assert "Historical Absolute G (Fix 1 only)" in settings and "0.00729" in settings and "cache/fix1" in settings
    health = source(cells, "health-summary")
    assert "Absolute G" not in health
    assert "| Relative G | 0 / 100 / 0 | 100 | 100 | 100 | -0.02 | 100 | 0.18 / 0.2 | 0.01 / 0.05 |" in health
    diagnostics = source(cells, "diagnostics")
    assert "| Relative G | 0 | 0 | unavailable | 0.02 | 1, 2, 3, 4, 5, 6, 7, 8, 9 |" in diagnostics
    assert "| 2 | 0.2 | 8 (selected) | 16 | 0.18 | 0.19 | 0.2 | 0.01 | 0.02 [-0.01, 0.03] |" in diagnostics
    assert "n=2: 1.5 audit s" in diagnostics and "<details>" in diagnostics
    effects = source(cells, "paired-effects")
    assert "| F -> Relative G | 4 | 0.23 [0.17, 0.29] | [0.19, 0.28] | 4 |" in effects
    assert "| Frozen -> K8 |" in effects and "| R -> Frozen |" in effects
    savings = source(cells, "sample-equivalence")
    assert "2.5 / 1.5 (1)" in savings and "9 / 4.5" in savings
    assert "unsupported draws 1/2000" in savings and "intervals withheld" in savings
    assert "1.432" not in savings and "No qualified sample saving" in source(cells, "conclusion")


@pytest.mark.parametrize("n,invalid,expected", [(2, 0, False), (4, 1, False), (4, 0, True)])
def test_inverse_support_is_distinct_from_paired_risk_precision(n, invalid, expected):
    comp = comparison(n=n, invalid=invalid)
    analysis = {"comparisons": {"F->Relative G": comp}}
    table = report._sample_equivalence(analysis).source
    assert ("1.5 [1.432, 1.987]" in table) is expected
    assert ("0.02 [0.0123, 0.0456]" in table) is expected
    effects = report._paired_effects(analysis).source
    assert ("[0.17, 0.29]" in effects) is (n >= 3)
    assert ("[0.19, 0.28]" in effects) is (n >= 3)
    assert ("Working retention checks pass" in report._conclusion(analysis).source) is expected


def test_initial_target_is_not_a_zero_grid_win():
    comp = comparison(n=4, invalid=0)
    comp["efficiency"]["point"].update(status="target_already_met_at_initialization", matching_budget=None, f=None)
    analysis = {"comparisons": {"F->Relative G": comp}}
    assert "Already met initially; not a win" in report._sample_equivalence(analysis).source
    assert "No qualified sample saving" in report._conclusion(analysis).source
