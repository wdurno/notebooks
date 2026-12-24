"""Artifact-only publication, schema errors and atomic refresh checks."""

import base64
from contextlib import contextmanager
from copy import deepcopy
import io
import json

import nbformat
import numpy as np
from PIL import Image
import pytest

from mnist_experiment.variance_governor import report
from test_variance_governor_analysis import record, records


def snapshot():
    return dict(protocol=report.PROTOCOL, progress=dict(status="running", stage="Phase 1", current=None,
        charged_hours=.2, remaining_hours=9.8, complete_fresh_blocks=0, planned_fresh_blocks=4,
        heartbeat="2026-12-17T00:00:00Z", forecast_hours=5., warnings=["Exploratory calibration"]),
        settings=[], records=[], readiness={}, development_selection={}, changes=[])


def prose(cells):
    return "\n".join(c.source for c in cells)


def test_empty_publish_has_progress_first_conclusion_last_and_no_executable_cells(tmp_path):
    data = snapshot()
    before = deepcopy(data)
    path = tmp_path/"report.ipynb"
    report.publish(data, path)
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    text = prose(book.cells)
    assert book.cells[0].id == report.PREFIX+"progress"
    assert book.cells[-1].id == report.PREFIX+"conclusion"
    assert "0/4" in text and "No completed fresh trajectories" in text
    assert "not zero performance" in text and "9.8 h" in text
    assert all(c.cell_type == "markdown" for c in book.cells)
    assert data == before


@pytest.mark.parametrize("kind", ["snapshot", "analysis", "records", "nonfinite"])
def test_bad_schema_never_replaces_existing_notebook(tmp_path, kind):
    path = tmp_path/"report.ipynb"
    report.publish(snapshot(), path)
    before = path.read_bytes()
    data = snapshot()
    if kind == "snapshot":
        data["protocol"] = "old"
    elif kind == "analysis":
        data["analysis"] = dict(protocol="old", schema_version=1)
    elif kind == "records":
        data["records"] = [record("A")]
        data["records"][0]["metrics"].pop()
    else:
        data["progress"]["charged_hours"] = float("nan")
    with pytest.raises(ValueError):
        report.publish(data, path)
    assert path.read_bytes() == before


def test_atomic_failure_preserves_previous_notebook_and_cleans_tempfile(tmp_path, monkeypatch):
    path = tmp_path/"report.ipynb"
    report.publish(snapshot(), path)
    before = path.read_bytes()
    def fail(*args):
        raise OSError("simulated replacement failure")
    monkeypatch.setattr(report.os, "replace", fail)
    with pytest.raises(OSError, match="replacement failure"):
        report.publish(snapshot(), path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_publication_preserves_unowned_cells_and_store_reservation(tmp_path):
    path = tmp_path/"report.ipynb"
    original = nbformat.v4.new_code_cell("raise RuntimeError('must not execute')", id="user-notes",
                                         execution_count=3, outputs=[nbformat.v4.new_output("stream", name="stdout", text="kept")])
    nbformat.write(nbformat.v4.new_notebook(cells=[original]), path)
    class Store:
        sizes = []
        @contextmanager
        def reserve(self, n):
            self.sizes.append(n)
            yield
    store = Store()
    report.publish(snapshot(), path, store)
    report.publish(snapshot(), path, store)
    book = nbformat.read(path, as_version=4)
    assert [c for c in book.cells if c.id == "user-notes"] == [original]
    assert book.cells[0].id == report.PREFIX+"progress"
    assert book.cells[-1].id == report.PREFIX+"conclusion"
    assert len({c.id for c in book.cells}) == len(book.cells)
    assert len(store.sizes) == 2 and min(store.sizes) > 0


def test_completed_snapshot_rebuild_keeps_relative_artifact_links_without_store(tmp_path):
    data = snapshot()
    data["artifact_root"] = str(tmp_path/"run")
    path = tmp_path/"results.ipynb"
    report.publish(data, path)
    book = nbformat.read(path, as_version=4)
    cell = next(c for c in book.cells if c.id == report.PREFIX+"artifacts")
    assert "(run/report_snapshot.json)" in cell.source
    assert str(tmp_path) not in cell.source
    assert book.cells[-1].id == report.PREFIX+"conclusion"


def test_populated_figures_are_nonblank_and_sparse_intervals_are_qualified(tmp_path):
    data = snapshot()
    data["records"] = records(1) + [record(p, partition="development") for p in report.LABELS]
    for r in data["records"]:
        r["fits"] = [dict(step=1, observations=4, governor_ltm_selected=32, governor_stm_selected=8,
                          governor_variance=.2, governor_fixed_variance=.1, governor_mean_motion=.3,
                          governor_ceiling=.3, governor_forecast_seconds=.1, governor_optimize_seconds=.2,
                          eviction_seconds=.02, compression_seconds=.01)]
    data["readiness"] = dict(status="passed", initialization=[dict(history=[
        dict(epoch=1, train_nll=100., validation_nll=110.), dict(epoch=2, train_nll=90., validation_nll=100.)])],
        audits=[dict(cheap_variance=.2, actual_variance=.3, policy="D", n=1)])
    data["development_selection"] = dict(selected=dict(D=dict(ceiling=.3, safety=2., retention_matched=True)))
    path = tmp_path/"report.ipynb"
    report.publish(data, path)
    book = nbformat.read(path, as_version=4)
    text = prose(book.cells)
    assert "fewer pairs show" in text and "not the FD term alone" in text
    assert "Paired B/D held-out risk" in text and "1/1" in text
    assert "A/C control" in text
    assert "min(256, init_size)" in text and "3,000 nominal grids for 45 epochs" in text
    assert "200 disjoint grids (4 in smoke runs)" in text
    assert "Fewer than" not in text or "three" in text
    images = [v["image/png"] for c in book.cells for v in c.get("attachments", {}).values()]
    assert len(images) >= 6
    for data in images:
        image = np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
        assert image.shape[0] >= 200 and image.shape[1] >= 500
        assert image.std() > 10
    json.loads(path.read_text())


def test_optional_recorded_images_and_schema_failures():
    data = snapshot()
    image = np.tile(np.linspace(0., 1., 84), (84, 1)).tolist()
    data["readiness"]["examples"] = [dict(stream_index=2, novel=True, reference=image, query=image)]
    cells = report.build_cells(data)
    assert any(c.id == report.PREFIX+"example-figure" and c.get("attachments") for c in cells)
    data["readiness"]["examples"][0]["query"] = [[0.]]
    with pytest.raises(ValueError, match="84-by-84"):
        report.build_cells(data)


def test_health_summary_averages_paths_and_distinguishes_empty_from_failed():
    rows = records(2)
    for row in rows:
        row["fits"] = []
    selected = [r for r in rows if r["policy"] == "D"]
    selected[0]["fits"] = [dict(governor_ltm_selected=0, governor_stm_selected=0,
        governor_selected=0, final_ewc=0., solver_failed=False)]
    selected[1]["fits"] = [dict(governor_ltm_selected=32, governor_stm_selected=8,
        governor_selected=40, final_ewc=.2, solver_failed=False)] * 3
    cell = report._health_table(rows)
    assert "| D | 16 / 4 | 50 | 50 | 0 |" in cell.source
    assert "not a failed solve" in cell.source
    assert report._health_table([record("D", partition="development")]) is None
    selected[0]["fits"][0].pop("solver_failed")
    assert "| D | 16 / 4 | 50 | 50 | unavailable |" in report._health_table(rows).source


def test_fresh_risk_dispersion_uses_replicas_not_checkpoint_count():
    data = snapshot()
    data["records"] = records(3)
    cells = report.build_cells(data)
    endpoints = next(c for c in cells if c.id == report.PREFIX+"endpoints")
    assert "Novel AUC mean +/- SD" in endpoints.source
    assert "SD is dispersion across complete replicas" in endpoints.source
    assert "+/- unavailable" not in endpoints.source


def test_dense_variance_trace_does_not_repeat_saved_contraction():
    row = record("Dense")
    row["fits"] = [dict(observations=4, governor_variance=.2,
                        governor_safety=2., governor_alpha=.5)]
    x, y = report._fit_series([row], "Dense", "governor_guarded_variance")
    assert x == [4]
    assert y == pytest.approx([.4])


@pytest.fixture
def captured_figures(monkeypatch):
    from matplotlib.figure import Figure
    figures = {}
    def capture(name, title, draw):
        figure = Figure(layout="constrained")
        draw(figure)
        figures[name] = figure
        return report._cell(name, title)
    monkeypatch.setattr(report, "_figure_cell", capture)
    return figures


def test_timing_stack_does_not_double_count_compression(captured_figures):
    row = record("B")
    row["fits"] = [dict(governor_forecast_seconds=.1, governor_optimize_seconds=.2,
                        eviction_seconds=.1, compression_seconds=.07)]
    report._timing_plot([row], {})
    axis = captured_figures["timing-figure"].axes[0]
    assert [p.get_height() for p in axis.patches] == pytest.approx([.1, .2, .03, .07])


def test_timing_stack_excludes_parent_audit_forecast(captured_figures):
    row = record("B")
    row["fits"] = [dict(governor_forecast_seconds=.1, parent_measurement_accounted=True)]
    report._timing_plot([row], {})
    assert captured_figures["timing-figure"].axes[0].patches[0].get_height() == 0.


def test_variance_panel_deduplicates_budget_and_uses_same_safety_for_fixed_mask(captured_figures):
    rows = [record(p) for p in ("C", "D", "Dense")]
    for row in rows:
        row["fits"] = [dict(observations=4, governor_variance=.02,
            governor_fixed_variance=.01, governor_safety=2., governor_ceiling=.3)]
    report._governor_plot(rows, {})
    lines = captured_figures["governor-figure"].axes[2].lines
    assert len(lines) == 5
    assert sum(line.get_label().startswith("Budget") for line in lines) == 1
    fixed = next(line for line in lines if line.get_label() == "D fixed-mask (guarded)")
    assert list(fixed.get_ydata()) == pytest.approx([.02])


def test_supplement_is_compact_collapsible_and_does_not_claim_bias(captured_figures):
    data = snapshot()
    data["readiness"]["supplementary_diagnostics"] = [dict(policy="D", n=1, cap=128,
        Qa=16, Qf=128, mean_gap=.002, sampling_floor=.001, full_gradient=2.,
        projected_gradient=.01, ltm_rms=.03, stm_rms=.001)]
    cells = report.build_cells(data)
    cell = next(c for c in cells if c.id == report.PREFIX+"response-audit")
    assert cell.source.startswith("<details>")
    assert "0.002" in cell.source and "2 / 0.01" in cell.source
    assert "not true bias" in cell.source and "not per-update histories" in cell.source
    assert cells[-1].id == report.PREFIX+"conclusion"


def test_efficiency_table_distinguishes_point_match_from_qualified_saving(captured_figures):
    data = snapshot()
    data["records"] = records(3)
    data["analysis"] = report.analyze(data["records"], draws=10)
    for value in data["analysis"]["efficiency"].values():
        value["qualified_saving"] = False
    cells = report.build_cells(data)
    source = next(c.source for c in cells if c.id == report.PREFIX+"efficiency")
    assert "Saving qualified" in source and "| Matched |" in source
    assert "| No |" in source and "Matched means only" in source
    assert "target_not_reached_at_observed_endpoint" not in source


def test_reference_self_crossing_exposes_fixed_budget_not_minimal_sample_comparison(captured_figures):
    data = snapshot()
    curve = [16., 10., 7., 7., 8.]
    data["records"] = [record(p, r, risk=curve) for r in range(3) for p in ("A", "C")]
    data["analysis"] = report.analyze(data["records"], draws=10, partial=True)
    own = report._reference_self_crossing(data["analysis"], "A->C")
    point = data["analysis"]["efficiency"]["A->C"]["point"]
    assert own["matching_budget"] == point["matching_budget"] == pytest.approx(5/3)
    assert point["f"] > 0
    cells = {c.id: c.source for c in report.build_cells(data)}
    assert "Reference's own sustained crossing 1.667 grids; treatment crossing 1.667 grids" in cells[report.PREFIX+"efficiency-qualifications"]
    assert "not estimates of the reference's minimum data requirement" in cells[report.PREFIX+"efficiency"]


def test_completed_conclusion_distinguishes_qualified_match_from_unproven_saving(captured_figures):
    data = snapshot()
    data["progress"]["status"] = "completed"
    data["records"] = records(3)
    data["analysis"] = report.analyze(data["records"], draws=10)
    assert data["analysis"]["efficiency"]["B->D"]["qualified_saving"]
    text = report.build_cells(data)[-1].source
    assert "Equal-budget online compute is 1.5x" in text
    assert "exploratory budget-relative match" in text and "not a comparison of minimum data requirements" in text
    data["analysis"]["efficiency"]["B->D"]["qualified_saving"] = False
    text = report.build_cells(data)[-1].source
    assert "No qualified budget-relative sample-saving result" in text
    assert "does not justify adding this governor" in text


def test_completed_progress_has_path_count_and_no_stale_active_label(captured_figures):
    data = snapshot()
    data["progress"].update(status="completed", current=None, active_operation="confirmation--grid",
                            novel_count=100, completed_fresh_paths=20, planned_fresh_paths=20, elapsed_hours=7.5)
    source = report.build_cells(data)[0].source
    assert "Fresh paths: **20/20**" in source
    assert "Operation: **Not active**" in source and "Novel grids:" not in source
    assert "Elapsed since first logged computation: 7.5 h" in source
    assert "earlier code authoring is not included" in source


def test_risk_panels_use_each_pair_intersection_and_frozen_initial_baseline(captured_figures):
    rows = [r for r in records(3) if not (r["policy"] == "D" and r["replica"] > 0)
            and not (r["policy"] == "C" and r["replica"] == 2)]
    for r in rows:
        r["frozen_novel_mse"] = r["metrics"][0]["novel_mse"] = 16.+9*r["replica"]
    analysis = report.analyze(rows, draws=10, partial=True)
    report._risk_plot(analysis)
    axes = captured_figures["risk-figure"].axes
    assert len(axes) == 4
    for index, (parent, treatment, count) in enumerate((("B", "D", 1), ("A", "C", 2))):
        for column in range(2):
            axis = axes[2*index+column]
            labels = [line.get_label() for line in axis.lines]
            assert any(label.startswith(parent+":") for label in labels)
            assert any(label.startswith(treatment+":") for label in labels)
            assert f"paired r={count}" in axis.get_title()
            frozen = next(line for line in axis.lines if line.get_label() == "Frozen initial model")
            expected = (16. if index == 0 else 20.5) if column == 0 else 4.
            assert list(frozen.get_ydata()) == pytest.approx([expected, expected])
    assert len({axis.get_xlim() for axis in axes}) == 1
    assert len({axis.get_ylim() for axis in axes}) == 1


def test_risk_panels_keep_partial_controls_visible_without_inventing_pairs(captured_figures):
    analysis = report.analyze([record("A")], draws=10, partial=True)
    report._risk_plot(analysis)
    axes = captured_figures["risk-figure"].axes
    assert not axes[0].lines
    assert "No completed paths" in [text.get_text() for text in axes[0].texts]
    assert "pairing pending" in axes[2].get_title()
    assert any(line.get_label().startswith("A:") for line in axes[2].lines)
    assert not any(line.get_label().startswith("C:") for line in axes[2].lines)


@pytest.mark.parametrize("horizon", [4, 100])
def test_efficiency_bars_show_recorded_endpoint_matching_budget_and_q(captured_figures, horizon):
    analysis = report.analyze(records(3), draws=10)
    for value in analysis["efficiency"].values():
        value["point"]["matching_budget"] *= horizon/4
        value["point"]["n_reference"] = horizon
    report._efficiency_plot(analysis)
    axis = captured_figures["efficiency-figure"].axes[0]
    widths = [bar.get_width() for bar in axis.patches]
    assert widths[::2] == pytest.approx([horizon]*4)
    assert widths[1::2] == pytest.approx([horizon*.5, horizon*.5, horizon*.75, horizon*.375])
    assert [text.get_text().split(" (r=")[0] for text in axis.get_yticklabels()] == ["B -> D", "A -> C", "A -> B", "A -> D"]
    assert all("q=" in text.get_text() for text in axis.texts)
    assert len(axis.texts) == 4


def test_efficiency_plot_excludes_unsupported_and_already_met_inverses(captured_figures):
    analysis = report.analyze(records(3), draws=10)
    analysis["efficiency"]["B->D"]["bootstrap"]["invalid"] = 1
    analysis["efficiency"]["A->C"]["point"]["status"] = "target_not_reached_at_observed_endpoint"
    analysis["efficiency"]["A->B"] = None
    analysis["efficiency"]["A->D"]["point"]["status"] = "target_already_met_at_initialization"
    assert report._efficiency_plot(analysis) is None
    assert "efficiency-figure" not in captured_figures


def test_detailed_statistics_are_collapsible_but_efficiency_table_remains(captured_figures):
    data = snapshot()
    data["records"] = records(1)
    data["analysis"] = report.analyze(data["records"], draws=10)
    cells = {c.id: c for c in report.build_cells(data)}
    for name in ("individual-effects", "efficiency-qualifications"):
        source = cells[report.PREFIX+name].source
        assert source.startswith("<details>\n<summary>") and source.endswith("</details>")
        assert "<details open" not in source
    efficiency = cells[report.PREFIX+"efficiency"].source
    assert "Unsupported draws" in efficiency and "| f | q | S |" in efficiency
    assert "<details>" not in efficiency


@pytest.mark.parametrize("policy,partition,operation,label", [
    ("A", "development", "initialization", "Initialization fitting"),
    ("D-v0p3", "confirmation", "initial_fisher", "Initial Fisher integration"),
    ("Dense", "confirmation", "confirmation--grid", "Fresh confirmation learning"),
])
def test_progress_uses_human_labels_and_scopes_forecast(captured_figures, policy, partition, operation, label):
    data = snapshot()
    unit = f"{policy}--head_r1-trajectory-{partition}--grid-0002-replay_ewc-0123456789abcdef-n0100"
    data["progress"].update(current=unit, active_operation=operation, novel_count=4)
    cell = report.build_cells(data)[0]
    visible, details = cell.source.split("<details>", 1)
    p = policy.split("-v")[0]
    assert f"{report.LABELS[p]} ({p}) / {partition} / replica 2" in visible
    assert label in visible
    assert ("Novel grids: 4" in visible) == (operation == "confirmation--grid")
    assert unit not in visible and unit in details
    assert "Remaining fresh-path forecast: 5 h" in visible
    assert "excludes unfinished initialization, calibration and audits" in visible
    assert "not a whole-study ETA" in visible
