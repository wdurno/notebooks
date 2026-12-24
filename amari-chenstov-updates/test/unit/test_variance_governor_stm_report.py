"""CPU-only artifact publication checks; no campaign, data or model execution."""

import base64
from contextlib import contextmanager
from copy import deepcopy
import io
import json
import time

import nbformat
import numpy as np
from PIL import Image
import pytest

from mnist_experiment.variance_governor_stm import report


@pytest.fixture(autouse=True)
def record_wall_seconds(record_property):
    start = time.perf_counter()
    yield
    record_property("wall_seconds", time.perf_counter() - start)


def snapshot():
    return dict(protocol=report.PROTOCOL, progress=dict(status="running", stage="Fix1A", current=None,
        charged_hours=.2, remaining_hours=9.8, complete_paths=0, planned_paths=20,
        complete_fresh_blocks=0, planned_fresh_blocks=4, completed_paths=0,
        heartbeat="2026-12-18T00:00:00Z"),
        settings=[dict(policy=p, label=label, c_l=10**.5 if p == "R" else 1.,
                       c_s=10. if "ridge" in p else 1., governor=p.startswith("G"),
                       fd_strength=0. if p == "R" else 3.34056320604949)
                  for p, label in report.LABELS.items()], records=[], analysis={})


def record(policy="G", replica=0, partition="confirmation", status="completed"):
    return dict(policy=policy, replica=replica, partition=partition, status=status,
        plan_hash=f"{partition}-{replica}", N=4, c_s=10. if "ridge" in policy else 1., ceiling=.3,
        metrics=[dict(n=n, observations=n*3, novel_mse=v, base_mse=4., learning_seconds=n*.2)
                 for n, v in enumerate([16., 12., 8., 6., 4.])],
        fits=[dict(observations=3*n, governor_stm_selected=k, governor_variance=.05,
                   governor_safety=2., governor_all_open_variance=.2, governor_ceiling=.3,
                   governor_caps=[0, 8, 32, 108], governor_cap_variances=[.04, .06, .1, .2],
                   governor_infeasible=False, governor_ltm_motion=.01*n,
                   governor_stm_motion=.02*n, governor_basis_seconds=.01,
                   governor_forecast_seconds=.02) for n, k in enumerate([108, 32, 0, 8], 1)])


def development_record(policy="F", replica=0, horizon=100, c_s=1., bound=None,
                       risk=5., dimensions=(108,), seconds=100., arrivals=1000):
    row = record(policy, replica, partition="development")
    risks = risk if isinstance(risk, (list, tuple)) else [risk] * (horizon + 1)
    row.update(N=horizon, c_s=c_s, ceiling=bound, learning_seconds=seconds,
        metrics=[dict(n=n, observations=int(n*arrivals/horizon), novel_mse=risks[n],
                      base_mse=4., learning_seconds=n*seconds/horizon) for n in range(horizon + 1)],
        fits=[dict(governor_stm_selected=k, governor_infeasible=False) for k in dimensions])
    return row


def comparison(parent="F", treatment="G", count=3):
    risk = [16., 12., 8., 6., 4.]
    return dict(parent=parent, treatment=treatment, n_pairs=count,
        auc_gain=dict(mean=1.2, ci=[.5, 1.9], favorable_replicas=count, bootstrap_ci=[.6, 1.8]),
        old_average_rms_gap=dict(mean=.02, ci=[-.01, .05]),
        old_endpoint_rms_gap=dict(mean=.03, ci=[-.02, .08]),
        paired_curves=dict(n=list(range(5)),
            parent=dict(novel_mse=risk, base_mse=[4.]*5, learning_seconds=[0., 1., 2., 3., 4.]),
            treatment=dict(novel_mse=[16., 8., 4., 3., 2.], base_mse=[4.]*5, learning_seconds=[0., 1., 2., 3., 4.])),
        efficiency=dict(n_pairs=count, point=dict(status="valid", matching_budget=2., target_mse=4.,
            f=.5, q=.5, S=1., n_reference=4, useful_target=True, parent_improvement_fraction=.75,
            parent_observations=12, treatment_observations=6, matched_old_rms_gap=.02),
            bootstrap=dict(draws=20, invalid=0, multiple_crossing_draws=0, ci=dict(
                matching_budget=[1.5, 2.5], f=[.4, .6], q=[.4, .6], S=[.8, 1.2])),
            full_budget_old_average_rms_gap=.02, full_budget_old_endpoint_rms_gap=.03,
            equal_budget_online_time_ratio=1., retention_within_working_tolerance=True, qualified_saving=True))


def populated():
    data = snapshot()
    data["records"] = [record(p, replica=r) for r in range(3) for p in report.LABELS]
    data["records"] += [record(p, partition="development") for p in report.LABELS]
    for r in data["records"]:
        if r["policy"] == "F":
            r["c_s"] = 1.
    data["analysis"] = dict(comparisons={f"{p}->{t}": comparison(p, t)
        for p, t in (*report.GOVERNOR_PAIRS, *report.REFERENCE_PAIRS, *report.RIDGE_PAIRS)},
        interaction=dict(mean=.1, ci=[-.1, .3], n_pairs=3))
    data["selection"] = dict(alternative=10., ceiling=.3, safety=2., reference=.1, cadence=1)
    data["readiness"] = dict(status="passed")
    return data


def prose(cells):
    return "\n".join(c.source for c in cells)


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
    yield figures
    for figure in figures.values():
        figure.clear()


def test_preserves_all_original_cells_and_metadata_after_original_conclusion(tmp_path):
    path = tmp_path / "results.ipynb"
    original = [nbformat.v4.new_markdown_cell("# Historical progress", id="plan20-variance-governor-progress",
                    metadata={"plan20_variance_governor": True}),
                nbformat.v4.new_code_cell("raise RuntimeError('must not execute')", id="original-code",
                    execution_count=7, outputs=[nbformat.v4.new_output("stream", name="stdout", text="kept\n")]),
                nbformat.v4.new_markdown_cell("![Kept](attachment:old.png)", id="original-image",
                    attachments={"old.png": {"image/png": "a2VwdA=="}}),
                nbformat.v4.new_markdown_cell("## Conclusion\nOriginal negative finding.",
                    id="plan20-variance-governor-conclusion", metadata={"plan20_variance_governor": True})]
    book = nbformat.v4.new_notebook(cells=original, metadata={"custom": {"kept": True}})
    nbformat.write(book, path)
    data = snapshot()
    before = deepcopy(data)
    report.publish(data, path)
    result = nbformat.read(path, as_version=4)
    nbformat.validate(result)
    assert result.cells[0].id == report.PREFIX + "progress"
    assert result.cells[1:len(original)+1] == original
    assert result.cells[len(original)+1].id == report.PREFIX + "settings"
    assert result.cells[-1].id == report.PREFIX + "conclusion"
    assert result.metadata == book.metadata
    assert data == before
    assert all("Fix1" in c.metadata.tags for c in result.cells if report.owned(c))
    assert not any(report.owned(c) for c in original)


def test_idempotent_refresh_keeps_original_cells_and_reserves_bytes(tmp_path):
    path = tmp_path / "results.ipynb"
    original = nbformat.v4.new_markdown_cell("User note", id="note")
    nbformat.write(nbformat.v4.new_notebook(cells=[original]), path)
    class Store:
        sizes = []
        @contextmanager
        def reserve(self, count):
            self.sizes.append(count)
            yield
    store = Store()
    report.publish(snapshot(), path, store)
    before = nbformat.read(path, as_version=4)
    update = snapshot()
    update["progress"]["stage"] = "Fix1B"
    report.publish(update, path, store)
    after = nbformat.read(path, as_version=4)
    assert len(before.cells) == len(after.cells)
    assert len({c.id for c in after.cells}) == len(after.cells)
    assert [c for c in after.cells if not report.owned(c)] == [original]
    assert "Fix1B" in after.cells[0].source and "Fix1A" not in after.cells[0].source
    assert len(store.sizes) == 2 and store.sizes[-1] == len(path.read_bytes())
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_is_unavailable_but_real_zeros_are_preserved():
    cells = report.build_cells({})
    text = prose(cells)
    assert "No completed fresh trajectories" in text
    assert "Missing evidence is not zero performance" in text
    assert "Charged: unavailable h" in cells[0].source
    assert "Fresh paths: **unavailable/unavailable**" in text
    assert "Generated:" in cells[0].source
    data = snapshot()
    data["progress"].update(charged_hours=0., warnings=["Incomplete audits"], reason="pilot")
    data["settings"][0]["c_s"] = None
    data["analysis"] = dict(comparisons={"F->G": dict(n_pairs=0, auc_gain=dict(mean=0., ci=None))})
    text = prose(report.build_cells(data))
    assert "Charged: 0 h" in text and "Incomplete audits" in text
    assert "| F -> G | 0 | 0 | unavailable | unavailable | unavailable |" in text
    assert "| R | Replay/EWC reference | 3.162 | unavailable | 0 | All open |" in text
    assert "| G | unavailable | unavailable | unavailable | unavailable | unavailable |" in text


def test_empty_publish_is_markdown_only_with_progress_first_and_conclusion_last(tmp_path):
    path = tmp_path / "empty.ipynb"
    result = report.publish(snapshot(), path)
    book = nbformat.read(path, as_version=4)
    assert result == dict(notebook=str(path), protocol=report.PROTOCOL)
    assert all(c.cell_type == "markdown" for c in book.cells)
    assert book.cells[0].id == report.PREFIX + "progress"
    assert book.cells[-1].id == report.PREFIX + "conclusion"
    assert "0/4" in book.cells[0].source and "0/20" in book.cells[0].source


def test_partial_fresh_data_never_invents_a_pair_or_zero_tail(captured_figures):
    data = snapshot()
    parent = record("F")
    treatment = record("G", status="running")
    treatment["metrics"] = treatment["metrics"][:3]
    data["records"] = [parent, treatment, record("F-ridge", replica=1)]
    cells = report.build_cells(data)
    axes = captured_figures["risk-figure"].axes
    assert "pairs=0" in axes[0].get_title()
    g = next(line for line in axes[0].lines if line.get_label().startswith("G "))
    assert list(g.get_xdata()) == [0, 1, 2]
    assert list(g.get_ydata()) == [16., 12., 8.]
    assert "partial" in g.get_label()
    assert not axes[2].lines or all(not line.get_label().startswith("G-ridge") for line in axes[2].lines)
    assert "no complete paired conclusion" in cells[-1].source
    assert "| F -> G | unavailable |" in prose(cells)


def test_each_governor_curve_uses_its_own_pair_intersection(captured_figures):
    data = snapshot()
    data["records"] = [record(p, r) for r in range(3) for p in report.LABELS
                       if not (p == "G" and r > 0) and not (p == "G-ridge" and r == 2)]
    for row in data["records"]:
        for metric in row["metrics"]:
            metric["novel_mse"] += 10 * row["replica"]
    report.build_cells(data)
    axes = captured_figures["risk-figure"].axes
    assert "pairs=1" in axes[0].get_title()
    assert "pairs=2" in axes[2].get_title()
    assert list(axes[0].lines[0].get_ydata()) == [16., 12., 8., 6., 4.]
    assert list(axes[2].lines[0].get_ydata()) == [21., 17., 13., 11., 9.]


def test_ambiguous_or_different_plan_pairs_are_not_pooled():
    rows = [record("F"), record("G")]
    rows[1]["plan_hash"] = "different"
    assert report._paired(rows, "F", "G") == []
    rows[1]["plan_hash"] = rows[0]["plan_hash"]
    assert len(report._paired(rows, "F", "G")) == 1
    assert report._paired(rows + [deepcopy(rows[0])], "F", "G") == []


def test_generated_figures_are_valid_nonblank_pngs_and_no_executable_cells(tmp_path):
    data = populated()
    before = deepcopy(data)
    path = tmp_path / "populated.ipynb"
    report.publish(data, path)
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    assert data == before
    images = [v["image/png"] for c in book.cells for v in c.get("attachments", {}).values()]
    assert len(images) == 4
    for encoded in images:
        pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB"))
        assert pixels.shape[0] >= 200 and pixels.shape[1] >= 700
        assert pixels.std() > 10
    for cell in book.cells:
        for name, attachment in cell.get("attachments", {}).items():
            (tmp_path / name).write_bytes(base64.b64decode(attachment["image/png"]))
    assert all(c.cell_type == "markdown" for c in book.cells)
    text = prose(book.cells)
    for policy in report.LABELS:
        assert f"| {policy} |" in text
    for parent, treatment in (*report.GOVERNOR_PAIRS, *report.REFERENCE_PAIRS, *report.RIDGE_PAIRS):
        assert f"| {parent} -> {treatment} |" in text
    assert "not the FD term alone" in text
    assert "inverse of a mean curve" in text and "2,000 draws" in text
    assert "f=1-n_policy/100" in text and "nine digit pairs" in text
    assert "not zero-sample wins" in text and "not an equivalence test" in text
    assert "true estimator bias" in text
    assert len(text) < 20000
    json.loads(path.read_text())


@pytest.mark.parametrize("failure", ["unsupported", "sparse", "initial", "unreached", "missing_bootstrap"])
def test_sample_interval_withholding_and_statuses(captured_figures, failure):
    data = populated()
    comp = data["analysis"]["comparisons"]["F->G"]
    value = comp["efficiency"]
    if failure == "unsupported":
        value["bootstrap"]["invalid"] = 1
    elif failure == "sparse":
        comp["n_pairs"] = value["n_pairs"] = 2
    elif failure == "initial":
        value["point"]["status"] = "target_already_met_at_initialization"
    elif failure == "unreached":
        value["point"]["status"] = "target_not_reached_at_observed_endpoint"
    else:
        value.pop("bootstrap")
    cells = report.build_cells(data)
    table = next(c.source for c in cells if c.id == report.PREFIX + "sample-equivalence")
    row = next(line for line in table.splitlines() if line.startswith("| F -> G |"))
    assert "[1.5, 2.5]" not in row and "[0.4, 0.6]" not in row
    assert ("withheld" in row) if failure in ("unsupported", "sparse", "missing_bootstrap") else ("not a win" in row or "no extrapolation" in row)
    qualifications = next(c.source for c in cells if c.id == report.PREFIX + "sample-qualifications")
    assert "F -&gt; G" not in qualifications
    assert "F -> G:" in qualifications and "saving qualified: not established" in qualifications


def test_self_crossing_exposes_identical_curves_and_fixed_budget_qualification(captured_figures):
    data = snapshot()
    comp = comparison()
    risk = [16., 10., 7., 7., 8.]
    comp["paired_curves"]["parent"]["novel_mse"] = risk
    comp["paired_curves"]["treatment"]["novel_mse"] = risk
    comp["efficiency"]["point"].update(target_mse=8., matching_budget=5/3, f=7/12)
    data["analysis"] = dict(comparisons={"F->G": comp})
    cells = report.build_cells(data)
    table = next(c.source for c in cells if c.id == report.PREFIX + "sample-equivalence")
    assert "1.667 / 1.667 [1.5, 2.5] (0)" in table
    assert "need not be the reference's minimum" in table
    assert "saving qualified: not established" in prose(cells)


def test_health_uses_joint_guarded_variance_once_and_missing_safety_is_missing(captured_figures):
    rows = [record("G")]
    rows[0]["fits"][1].pop("governor_safety")
    report._health_plot(rows)
    axis = captured_figures["health-figure"].axes[1]
    line = next(line for line in axis.lines if line.get_label() == "G: joint guarded V")
    assert list(line.get_xdata()) == [1, 3, 4]
    assert list(line.get_ydata()) == pytest.approx([.1, .1, .1])
    assert sum(line.get_label().startswith("Bound") for line in axis.lines) == 1


def test_zero_dimension_is_stm_frozen_not_a_zero_ltm_update(captured_figures):
    data = snapshot()
    row = record()
    row["fits"] = [dict(governor_stm_selected=0, governor_infeasible=False,
        governor_ltm_motion=.1, governor_stm_motion=0., governor_basis_seconds=0., governor_forecast_seconds=0.)]
    data["records"] = [row]
    text = prose(report.build_cells(data))
    assert "| G | 0 | 100 | 0 | 0 | 0 |" in text
    assert "frozen STM still permits LTM learning" in text
    row["fits"][0].pop("governor_infeasible")
    text = prose(report.build_cells(data))
    assert "| G | 0 | 100 | unavailable | 0 | 0 |" in text


def test_optional_nested_wrappers_comparisons_and_partial_fields(captured_figures):
    data = snapshot()
    row = record()
    metadata = {key: row.pop(key) for key in ("policy", "partition", "replica", "plan_hash")}
    row["metrics"] = [{"novel_count": m["n"], **{k: v for k, v in m.items() if k != "n"}} for m in row["metrics"]]
    data["records"] = [dict(metadata=metadata, summary=dict(N=4), **row)]
    data["analysis"] = dict(comparisons={"G/F": comparison()}, selection=None, readiness=None)
    cells = report.build_cells(data)
    assert "pairs=3" in captured_figures["risk-figure"].axes[0].get_title()
    assert "| F -> G | 3 | 1.2 [0.5, 1.9]" in prose(cells)
    assert "bootstrap sensitivity" in prose(cells)


def test_sparse_paired_effects_do_not_display_supplied_intervals(captured_figures):
    data = populated()
    data["analysis"]["comparisons"]["F->G"]["n_pairs"] = 2
    cells = report.build_cells(data)
    table = next(c.source for c in cells if c.id == report.PREFIX + "paired-effects")
    assert "| F -> G | 2 | 1.2 |" in table
    assert "Two or fewer pairs give weak precision" in cells[-1].source


@pytest.mark.parametrize("kind", ["records", "settings", "analysis", "metrics", "protocol"])
def test_bad_structure_does_not_replace_notebook(tmp_path, kind):
    path = tmp_path / "results.ipynb"
    report.publish(snapshot(), path)
    before = path.read_bytes()
    data = snapshot()
    if kind in ("records", "settings"):
        data[kind] = ["not a scalar mapping"]
    elif kind == "metrics":
        data["records"] = [dict(metrics=[1, 2])]
    elif kind == "protocol":
        data["analysis"]["protocol"] = "another-protocol"
    else:
        data["analysis"] = ["wrong shape"]
    with pytest.raises(ValueError):
        report.publish(data, path)
    assert path.read_bytes() == before


def test_atomic_replace_failure_cleans_temporary_file_and_keeps_old_notebook(tmp_path, monkeypatch):
    path = tmp_path / "results.ipynb"
    report.publish(snapshot(), path)
    before = path.read_bytes()
    def fail(*args):
        raise OSError("simulated replace failure")
    monkeypatch.setattr(report.os, "replace", fail)
    with pytest.raises(OSError, match="simulated replace failure"):
        report.publish(snapshot(), path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_artifact_links_are_relative_and_publication_does_not_write_to_store(tmp_path):
    root = tmp_path / "run artifacts"
    root.mkdir()
    # Artifacts can be opaque: this reporter must not load or repair them.
    artifact = root / "analysis.json"
    artifact.write_text("opaque committed artifact")
    data = snapshot()
    data["artifact_root"] = str(root)
    before = artifact.read_bytes()
    path = tmp_path / "report.ipynb"
    report.publish(data, path)
    book = nbformat.read(path, as_version=4)
    cell = next(c for c in book.cells if c.id == report.PREFIX + "artifacts")
    assert "(run%20artifacts/analysis.json)" in cell.source
    assert "readiness.json" not in cell.source and str(tmp_path) not in cell.source
    assert artifact.read_bytes() == before
    assert list(root.iterdir()) == [artifact]
    assert book.cells[-1].id == report.PREFIX + "conclusion"


def test_main_progress_and_frozen_selection_schema(captured_figures):
    data = populated()
    data["progress"].update(complete_fresh_blocks=2, planned_fresh_blocks=4,
        complete_paths=12, planned_paths=20, completed_paths=35, forecast_hours=1.2,
        current="confirmation/2/G-ridge-cs10-v0.3-s2/n100")
    cells = report.build_cells(data)
    assert "Complete/planned paired blocks: **2/4**" in cells[0].source
    assert "Fresh paths: **12/20**" in cells[0].source
    assert "including development): 35" in cells[0].source
    assert "Remaining fresh-path forecast: 1.2 h" in cells[0].source
    assert "STM FD + governor + ridge alternative (G-ridge) / confirmation / replica 2 / target n100" in cells[0].source
    scales = next(c.source for c in cells if c.id == report.PREFIX + "development")
    assert "Alternative c_S: 10" in scales and "all-open reference scale: 0.1" in scales
    assert "absolute ceiling: 0.3" in scales and "safety: 2" in scales
    assert "basis refresh cadence: 1 fits" in scales
    assert "Secondary interaction: 0.1 [-0.1, 0.3]" in prose(cells)


def test_development_ridge_survey_uses_only_full_paths_and_equal_replica_means(captured_figures):
    rows = [development_record("F" if c_s == 1 else "F-ridge", r, c_s=c_s, risk=risk)
            for c_s, risks in ((.1, [3., 7.]), (1., [2., 4.]), (10., [2.5, 3.5]))
            for r, risk in enumerate(risks)]
    rows += [development_record("F-ridge", horizon=30, c_s=.1, risk=1000.)]
    rows[0]["novel_auc"] = 999.
    rows[0]["fits"][0]["governor_spectrum"] = [123456789.] * 108
    cell = report._development_plot(rows, dict(alternative=10.))
    axis = captured_figures["development-figure"].axes[0]
    means = next(line for line in axis.lines if line.get_label() == "Mean")
    assert list(means.get_xdata()) == [.1, 1., 10.]
    assert list(means.get_ydata()) == pytest.approx([5., 3., 3.])
    assert [len(p.get_offsets()) for p in axis.collections] == [2, 2, 2, 1]
    assert axis.get_xscale() == "log" and "100 novel grids only" in axis.get_title()
    assert len(axis.get_legend().get_texts()) == 3
    assert "123456789" not in cell.source


def test_development_retention_uses_corresponding_ridge_and_parent_prefix(captured_figures):
    parents = [development_record("F-ridge", c_s=.1, risk=100.),
               development_record("F-ridge", c_s=10., risk=[900.] + [5.]*30 + [10.]*70)]
    governed = development_record("G-ridge", horizon=30, c_s=10., bound=.3, risk=[900.] + [2.]*30)
    report._development_plot(parents + [governed])
    axis = captured_figures["development-figure"].axes[1]
    line = next(line for line in axis.lines if line.get_gid() == "G-ridge:cS=10:n=30")
    assert list(line.get_xdata()) == [.3]
    assert list(line.get_ydata()) == pytest.approx([3.])
    assert len(axis.collections[0].get_facecolors()) == 1
    governed["metrics"][-1]["base_mse"] = 9.
    report._development_plot(parents + [governed])
    axis = captured_figures["development-figure"].axes[1]
    assert len(axis.collections[0].get_facecolors()) == 0


def test_development_gain_averages_paired_differences_and_checks_every_replica(captured_figures):
    rows = [development_record("F", r, risk=base) for r, base in enumerate([8., 4.])]
    rows += [development_record("G", r, horizon=30, bound=.3, risk=treatment)
             for r, treatment in enumerate([3., 6.])]
    rows += [development_record("F", 2, risk=1000.)]
    rows[3]["metrics"][-1]["base_mse"] = 9.
    cell = report._development_plot(rows)
    axis = captured_figures["development-figure"].axes[1]
    line = next(line for line in axis.lines if line.get_gid() == "G:cS=1:n=30")
    assert list(line.get_ydata()) == pytest.approx([1.5])
    assert len(axis.collections[0].get_facecolors()) == 0
    assert "n=30: 1/2" in cell.source


def test_saved_reference_crossing_is_authoritative_and_odd_plot_hides_unused_axis(captured_figures):
    data = snapshot()
    comp = comparison()
    comp["efficiency"]["point"].update(reference_self_crossing=dict(status="valid", matching_budget=3.),
                                        incremental_grids_saved=1.)
    data["analysis"] = dict(comparisons={"F->G": comp})
    cells = report.build_cells(data)
    assert "3 / 2 [1.5, 2.5] (1)" in prose(cells)
    assert "Reference self-crossing: 3 grids; G crossing: 2 grids; descriptive incremental grids saved: 1." in cells[-1].source
    figure = captured_figures["sample-equivalence-figure"]
    assert figure.axes[0].get_visible() and not figure.axes[1].get_visible()


@pytest.mark.parametrize("own,incremental", [(2., 0.), (1.5, -.5)])
def test_saved_incremental_zero_and_negative_are_reported_in_table_and_conclusion(captured_figures, own, incremental):
    data = snapshot()
    comp = comparison()
    comp["efficiency"]["point"].update(reference_self_crossing=dict(status="valid", matching_budget=own),
                                        incremental_grids_saved=incremental)
    data["analysis"] = dict(comparisons={"F->G": comp})
    cells = report.build_cells(data)
    table = next(c.source for c in cells if c.id == report.PREFIX + "sample-equivalence")
    assert f"{own:g} / 2 [1.5, 2.5] ({incremental:g})" in table
    assert f"descriptive incremental grids saved: {incremental:g}." in cells[-1].source


def test_explicit_unsupported_saved_crossing_does_not_fall_back_to_paired_curve(captured_figures):
    data = snapshot()
    comp = comparison()
    comp["efficiency"]["point"].update(reference_self_crossing=dict(
        status="target_already_met_at_initialization", matching_budget=None), incremental_grids_saved=None)
    data["analysis"] = dict(comparisons={"F->G": comp})
    cells = report.build_cells(data)
    assert "unavailable / 2 [1.5, 2.5] (unavailable)" in prose(cells)
    assert "Reference self-crossing: unavailable grids; G crossing: 2 grids; descriptive incremental grids saved: unavailable." in cells[-1].source


def test_development_n30_prefix_and_n100_same_policy_ceiling_are_never_pooled(captured_figures):
    report._development_plot([development_record("F", risk=8.),
        development_record("G", horizon=30, bound=.3, risk=2., dimensions=(108,), seconds=300., arrivals=300),
        development_record("G", bound=.3, risk=6., dimensions=(0,), seconds=600., arrivals=1000)])
    axes = captured_figures["development-figure"].axes
    gains = {line.get_gid(): line for line in axes[1].lines if line.get_gid()}
    assert list(gains["G:cS=1:n=30"].get_ydata()) == pytest.approx([6.])
    assert list(gains["G:cS=1:n=100"].get_ydata()) == pytest.approx([2.])
    assert gains["G:cS=1:n=30"].get_marker() == "o"
    assert gains["G:cS=1:n=100"].get_marker() == "s"
    assert [p.get_width() for p in axes[2].patches] == pytest.approx([0., 0., 1.])
    assert len(axes[2].get_yticklabels()) == 1
    assert "n=100, r=1" in axes[2].get_yticklabels()[0].get_text()
    assert "G cS=1, v=0.3" in axes[2].get_yticklabels()[0].get_text()
    assert [p.get_width() for p in axes[3].patches] == pytest.approx([.1, .6])


def test_development_occupancy_and_cost_weight_paths_not_fits_or_total_counts(captured_figures):
    rows = [development_record("F", dimensions=(108,)),
            development_record("G", 0, bound=.3, dimensions=(0,), seconds=100., arrivals=100),
            development_record("G", 1, bound=.3, dimensions=(108,)*9, seconds=300., arrivals=1000)]
    report._development_plot(rows, dict(alternative=10., ceiling=.3))
    axes = captured_figures["development-figure"].axes
    assert [p.get_width() for p in axes[2].patches] == pytest.approx([.5, 0., .5])
    assert len(axes[2].get_yticklabels()) == 1
    assert "r=2" in axes[2].get_yticklabels()[0].get_text()
    assert [p.get_width() for p in axes[3].patches] == pytest.approx([.1, .65])
    assert axes[2].patches[0].get_linewidth() == pytest.approx(1.2)


def test_development_groups_keep_ridge_bound_horizon_and_replica_specific_prefixes(captured_figures):
    rows = [development_record("G-ridge", c_s=c_s, bound=bound, horizon=n, replica=r, dimensions=(32,))
            for c_s, bound, n, r in ((10., .3, 100, 0), (10., .6, 100, 0),
                                     (.1, .3, 100, 0), (10., .3, 30, 1))]
    report._development_plot(rows)
    axes = captured_figures["development-figure"].axes
    assert len(axes[2].patches) == 12
    labels = [t.get_text() for t in axes[2].get_yticklabels()]
    assert len(set(labels)) == 4
    assert any("cS=0.1" in text for text in labels)
    assert any("v=0.6" in text for text in labels)
    assert any("n=30" in text for text in labels)
    assert len(axes[3].patches) == 4


def test_development_missing_arrival_clock_is_not_replaced_with_novel_count(captured_figures):
    row = development_record("G", bound=.3)
    row["metrics"][-1].pop("observations")
    report._development_plot([row])
    axes = captured_figures["development-figure"].axes
    assert len(axes[2].patches) == 3
    assert not axes[3].patches


def test_development_many_candidates_have_compact_legends_and_keep_selected_bound(captured_figures):
    rows = [development_record("F"), development_record("F-ridge", c_s=10.)]
    for bound in (.001, .003, .01, .03, .1):
        for policy, c_s in (("G", 1.), ("G-ridge", 10.)):
            rows += [development_record(policy, c_s=c_s, bound=bound, horizon=n, risk=4., dimensions=(32,))
                     for n in (30, 100)]
    report._development_plot(rows, dict(alternative=10., ceiling=.01))
    axes = captured_figures["development-figure"].axes
    for axis in axes:
        legend = axis.get_legend()
        assert legend is None or len(legend.get_texts()) <= 5
    gain = axes[1]
    assert gain.get_xscale() == "log"
    assert sum(line.get_label() == "Retained bound" for line in gain.lines) == 1
    assert len(axes[2].get_yticklabels()) == 10
    assert len(axes[3].get_yticklabels()) == 12
    for policy, c_s in (("G", 1.), ("G-ridge", 10.)):
        for n in (30, 100):
            line = next(line for line in gain.lines if line.get_gid() == f"{policy}:cS={c_s:g}:n={n}")
            assert list(line.get_xdata()) == [.001, .003, .01, .03, .1]


def test_qualified_full_budget_result_and_unfavorable_conclusion(captured_figures):
    data = populated()
    comp = data["analysis"]["comparisons"]["F->G"]
    comp["efficiency"]["point"]["n_reference"] = 100
    cells = report.build_cells(data)
    assert "qualifies an exploratory fixed-budget match" in cells[-1].source
    assert "Equal-budget online compute is 1x" in cells[-1].source
    comp["auc_gain"].update(mean=-1., ci=[-2., -.1])
    comp["old_average_rms_gap"]["mean"] = .2
    comp["efficiency"]["qualified_saving"] = False
    source = report.build_cells(data)[-1].source
    assert "G has no lower mean novel budget risk than F" in source
    assert "exceed the .10-pixel working tolerance" in source
    assert "No qualified full-budget sample saving" in source


def test_completed_assessment_is_not_labeled_live_partial(captured_figures):
    data = populated()
    data["progress"]["status"] = "completed"
    cells = report.build_cells(data)
    fresh = next(c.source for c in cells if c.id == report.PREFIX + "fresh")
    assert "Completed fresh assessment: 15 paths across 3 replicas" in fresh
    assert "Live partial" not in fresh
    assert "No computational work remains." in cells[0].source
    assert "pending development" not in cells[0].source
    assert "Reason: Normal completion" in cells[0].source


def test_conclusion_reports_equal_path_infeasibility_without_development_pooling(captured_figures):
    data = snapshot()
    one = record("G", replica=0)
    two = record("G", replica=1)
    one["fits"] = [dict(governor_stm_selected=0, governor_infeasible=True)]
    two["fits"] = [dict(governor_stm_selected=108, governor_infeasible=False)] * 9
    data["records"] = [one, two, record("G", partition="development")]
    source = report.build_cells(data)[-1].source
    assert "G: 50% STM-frozen, 50% infeasible" in source
    assert "An infeasible fallback is not ceiling compliance" in source
    assert "do not isolate the policy's benefit from simply freezing STM" in source
    data["records"] = [record("G", partition="development")]
    assert "Fresh governor use" not in report.build_cells(data)[-1].source


def test_conclusion_distinguishes_nominal_predictive_intervals_and_reference_score(captured_figures):
    data = populated()
    source = report.build_cells(data)[-1].source
    assert "The nominal paired 95% interval for the gain is above zero." in source
    assert "Against common R, S point estimates are F=1, G=1" in source
    assert "not a paired test of their difference" in source
    assert "\n\nG-ridge has lower" in source
    data["analysis"]["comparisons"]["F->G"]["auc_gain"].update(mean=-1., ci=[-2., -.1])
    assert "The nominal paired 95% interval for the gain is below zero." in report.build_cells(data)[-1].source


def test_health_dimension_mean_is_not_mislabeled_as_an_individual_decision(captured_figures):
    rows = [record("G", replica=0), record("G", replica=1)]
    rows[0]["fits"] = [dict(governor_stm_selected=0)]
    rows[1]["fits"] = [dict(governor_stm_selected=108)]
    cell = report._health_plot(rows)
    axis = captured_figures["health-figure"].axes[0]
    assert list(axis.lines[0].get_ydata()) == [54.]
    assert axis.get_title() == "Mean STM dimension"
    assert "Mean selected dimension" in axis.get_ylabel()
    assert "Mean dimensions need not be tested choices" in cell.source
