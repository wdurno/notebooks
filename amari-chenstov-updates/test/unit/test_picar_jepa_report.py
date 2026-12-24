import json
from pathlib import Path

import nbformat
import pytest

from numerical_experiment.picar_jepa import report


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _seal(root, name, **summary):
    directory = root / "units" / name
    _write(directory / "summary.json", summary)
    (directory / "COMPLETED").touch()
    return directory


def test_render_static_report_in_scientific_order(tmp_path):
    root, target = tmp_path / "run", tmp_path / "results" / "results.ipynb"
    _write(root / "progress.json", {"phase": "1E", "operation": "frozen probes", "status": "running",
                                    "elapsed_hours": 2.25, "cap_hours": 10, "forecast_hours": 8.5,
                                    "completed": 3, "forecast": {"collection": {"hours": 1.5}},
                                    "warnings": ["Partial panel"]})
    _seal(root, "train", metadata={"kind": "train", "key": "fit-c", "condition": "C-large", "seed": 7},
          seconds=18, coverage={"train": {"intervals": 120, "windows": 114, "episodes": 4}},
          history=[{"step": 4, "train_prediction": 2.0, "train_sigreg": 0.3, "dev_prediction": 3,
                    "effective_rank": 8, "distinct_experience": 16},
                   {"step": 8, "train_prediction": 1.5, "train_sigreg": 0.1,
                    "effective_rank": 9, "distinct_experience": 24}])
    _seal(root, "probes", kind="probes", key="panel", status="partial", seed=7,
          curves=[{"condition": condition, "target": "blocked", "metric": "log_loss", "labels": budget,
                   "value": value, "n_layouts": 5}
                  for condition, budget, value in (("C-large", 32, .69), ("C-large", 64, .54), ("B-large", 64, .62))]
          + [{"condition": "C-large", "target": "contact", "metric": "auroc", "labels": 32, "value": None}],
          paired=[{"comparison": "C-large - B-large", "metric": "blocked log loss", "difference": -.08,
                   "ci_low": -.12, "ci_high": -.04, "n_layouts": 5, "note": "Conditional on the fits"}])
    branch = _seal(root, "branches", kind="branches", condition="C-large", seed=7,
                   branches=[{"horizon_seconds": 3, "variant": "permuted commands", "match_fraction": 0.5,
                              "eligible_pairs": 8, "total_pairs": 12, "early_ends": {"contact": 4},
                              "contacts": {"barrier": 4}},
                             {"horizon_seconds": 1, "variant": "actual commands", "match_fraction": .70,
                              "eligible_pairs": 12, "total_pairs": 12}],
                   recordings=[{"path": "branch clip.mp4", "label": "Saved clip"},
                               {"path": "missing.mp4", "label": "Missing clip"},
                               {"path": "../../../outside.mp4", "label": "Outside clip"}])
    (branch / "branch clip.mp4").touch()
    (tmp_path / "outside.mp4").touch()

    assert report.render(root, target) == target
    book = nbformat.read(target, as_version=4)
    nbformat.validate(book)
    assert all(cell.cell_type == "markdown" for cell in book.cells)
    cells = {cell.id: cell for cell in book.cells}
    assert list(cells) == ["plan23-intro", "plan23-progress", "plan23-coverage", "plan23-training",
                           "plan23-training-curves", "plan23-probes", "plan23-probe-curves-0", "plan23-probe-counts",
                           "plan23-branches", "plan23-paired", "plan23-recordings"]
    assert "D1" in cells["plan23-intro"].source
    for term in ("2.25", "8.5", "hours: 1.5", "Partial panel", "fit-c", "partial", "measured seconds: 18"):
        assert term in cells["plan23-progress"].source
    assert "intervals: 120; windows: 114; episodes: 4" in cells["plan23-coverage"].source
    for key in ("plan23-training-curves", "plan23-probe-curves-0"):
        assert cells[key].attachments[f"{key}.png"]["image/png"].startswith("iVBORw0KGgo")
    assert "undefined" in cells["plan23-probe-counts"].source
    branches = cells["plan23-branches"].source
    assert branches.index("actual commands") < branches.index("permuted commands")
    assert "50.0% | 8 / 12 | contact: 4 | barrier: 4" in branches
    assert "C-large - B-large" in cells["plan23-paired"].source
    assert "-0.08" in cells["plan23-paired"].source
    recordings = cells["plan23-recordings"].source
    assert '<details>' in recordings and "../run/units/branches/branch%20clip.mp4" in recordings
    assert "Missing clip" not in recordings and "Outside clip" not in recordings


def test_only_sealed_summary_files_are_opened(tmp_path, monkeypatch):
    root, target = tmp_path / "run", tmp_path / "results.ipynb"
    complete = _seal(root, "valid", kind="train", key="recorded", status="unavailable",
                     history=[{"step": 1, "train_prediction": 1}])
    partial = root / "units" / "pending"
    partial.mkdir()
    (partial / "summary.json").write_text("not even JSON", encoding="utf-8")
    (complete / "checkpoint.pt").touch()
    (root / "progress.json").write_text("{}", encoding="utf-8")
    opened = []
    original = Path.open

    def track(path, *args, **kwargs):
        if path.is_relative_to(root):
            opened.append(path.relative_to(root).as_posix())
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    report.render(root, target)
    assert opened == ["progress.json", "units/valid/summary.json"]
    source = "\n".join(cell.source for cell in nbformat.read(target, as_version=4).cells)
    assert "1 sealed units; 1 unsealed units omitted" in source
    assert "recorded | train | - | - | unavailable" in source
    assert "No sealed training traces yet" in source
    assert "No sealed probe learning curves yet" in source

    (partial / "COMPLETED").touch()
    with pytest.raises(ValueError, match=r"units/pending/summary\.json"):
        report.render(root, target)
    assert "1 unsealed units omitted" in target.read_text(encoding="utf-8")


def test_campaign_shards_native_probes_and_paired_crossings(tmp_path):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    _write(root / "progress.json", {"completed": ["archive-1", "archive-0", "probe-c-small", "paired"]})
    for index in range(2):
        _seal(root, f"archive-{index}", kind="data", panel="archive", transitions=100, episodes=5,
              layouts=2, active_seconds=2.5)
    _seal(root, "probe-c-small", kind="probe", condition="C", seed=2,
          probe={"schema_version": 1, "rows": [{"budget": 32, "blocked": {
              "log_loss": .4, "accuracy": .8, "prevalence_log_loss": .7, "layouts": 5, "n": 12,
              "positives": 5, "strata": {"fully_obstructed": {"log_loss": .6, "layouts": 2, "n": 4}}},
              "bearing": {"mae_deg": 22., "layouts": 3, "n": 4, "visibility": {
                  "occluded": {"mae_deg": 35., "layouts": 2, "n": 2}}}}]})
    _seal(root, "paired", kind="pair", seed=2, comparisons={"C-large - B-large": {
        "mean_blocked_log_loss_difference": {"mean": -.12, "ci95": [-.21, -.02], "layouts": 5},
        "crossing": {"reference_budget": 1024, "candidate": {"budget": 256, "status": "reached"},
                     "reference": {"budget": 512, "status": "reached"}}}})
    _seal(root, "dev-probe-C-16", kind="probe", phase="1C", condition="C", seed=91,
          probe={"rows": [{"budget": 16, "blocked": {"log_loss": .3, "layouts": 2}}]})
    _seal(root, "branch-core-C-large-2", kind="branch", condition="C-large", seed=2,
          branches={"horizons": {"3": {"eligible_pairs": 6, "total_pairs": 12,
                                        "eligible_layouts": 1, "total_layouts": 2, "physically_distinct_pairs": 5,
                                        "match": {"mean": .75}, "permuted_match": {"mean": .5},
                                        "no_motion_match": {"mean": .5}, "match_minus_permuted": {"mean": .25},
                                        "first_contact_counts": {"barrier": 4}, "early_end_counts": {"collision": 3}}}})
    _seal(root, "final-audit", kind="audit", status="passed", conclusions=["Action sensitivity was measured.",
          "No autonomous navigation claim. <draft>", 3])

    report.render(root, output)
    cells = {cell.id: cell.source for cell in nbformat.read(output, as_version=4).cells}
    assert cells["plan23-progress"].index("archive-1") < cells["plan23-progress"].index("archive-0")
    assert "active shard seconds: 5" in cells["plan23-progress"]
    assert "transitions: 200" in cells["plan23-coverage"]
    assert "layout counts across shards (not deduplicated): 4" in cells["plan23-coverage"]
    assert "C-small (seed 2) | blocked | log&#95;loss | fully&#95;obstructed | 32 | 0.6 | 2 | 4" in cells["plan23-probe-counts"]
    assert "occluded | 32 | 35 | 2 | 2" in cells["plan23-probe-counts"]
    assert "Mean blocked log loss | -0.12 | &#91;-0.21, -0.02&#93; | 5" in cells["plan23-paired"]
    assert "candidate: 256 labels; reference: 512 labels" in cells["plan23-paired"]
    assert "calibration" in cells["plan23-development"].lower()
    assert "width 16" not in cells["plan23-probe-counts"]
    assert "75.0% | 50.0% | 50.0% | +25.0% | 6 / 12 | 1 / 2" in cells["plan23-branches"]
    assert "collision: 3 | barrier: 4" in cells["plan23-branches"]
    assert cells["plan23-conclusions"].endswith("- Action sensitivity was measured.\n"
                                              "- No autonomous navigation claim. &lt;draft&gt;")


def test_editorial_conclusion_only_follows_the_reviewed_audit(tmp_path):
    root, output = tmp_path / "run", tmp_path / "results.ipynb"
    audit = _seal(root, "final-audit", status="passed", conclusions=["Audit complete."])
    for digest in (report.PILOT_AUDIT, "another-run"):
        _write(audit / "COMPLETED", {"manifest_sha256": digest})
        report.render(root, output)
        last = nbformat.read(output, as_version=4).cells[-1]
        if digest == report.PILOT_AUDIT:
            assert last.id == "plan23-findings"
            assert "58-63%" in last.source and "SIGReg" in last.source
        else:
            assert last.id == "plan23-conclusions"


def test_atomic_publication_preserves_previous_notebook_on_failure(tmp_path, monkeypatch):
    root, target = tmp_path / "empty", tmp_path / "results.ipynb"
    report.render(root, target)
    before = target.read_bytes()
    _write(root / "progress.json", {"status": "refreshed"})

    def fail(staged, output):
        assert Path(staged).parent == target.parent
        assert output == target and target.read_bytes() == before
        assert "refreshed" in Path(staged).read_text(encoding="utf-8")
        raise OSError("replace failed")

    with monkeypatch.context() as patch:
        patch.setattr(report.os, "replace", fail)
        with pytest.raises(OSError, match="replace failed"):
            report.render(root, target)
    assert target.read_bytes() == before
    assert not list(tmp_path.glob(".plan23-report-*"))
    report.render(root, target)
    assert "refreshed" in target.read_text(encoding="utf-8")


def test_report_cannot_publish_inside_immutable_units(tmp_path):
    root = tmp_path / "run"
    unit = _seal(root, "sealed")
    for target in (unit / "results.ipynb", root / "units" / "new" / "results.ipynb"):
        with pytest.raises(ValueError, match="cannot publish"):
            report.render(root, target)
        assert not target.exists()


def test_progress_only_refresh_reuses_unchanged_training_plot(tmp_path):
    root, output = tmp_path / "run", tmp_path / "report.ipynb"
    _seal(root, "train", kind="train", key="cache-test", history=[{"step": 1, "train_prediction": 9.123}])
    report._png.cache_clear()
    report.render(root, output)
    assert report._png.cache_info().misses == 1
    _write(root / "progress.json", {"elapsed_hours": 6, "status": "running"})
    report.render(root, output)
    assert report._png.cache_info().hits == 1
    _seal(root, "train-next", kind="train", history=[{"step": 1, "train_prediction": 9.456}])
    report.render(root, output)
    assert report._png.cache_info().misses == 2


def test_gallery_uses_saved_starts_replays_only_missing_topdown_and_links_clips(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    from numerical_experiment.picar_jepa import evaluation, gallery

    root, target = tmp_path / "run", tmp_path / "report.ipynb"
    unit = root / "units" / "branch-core"
    start = np.full((12, 16, 3), 32, dtype=np.uint8)
    captured = {"history_rgb": np.stack([start] * 3), "history_t_s": [0., 1., 2.], "difficulty": .5,
                "maneuver_seed": 10, "scenario": 1, "start_contact": 0, "horizon_s": [1., 3., 5.],
                "planned_action": np.zeros((4, 5, 4)), "planned_dt": np.ones((4, 5)),
                "future_rgb": np.full((4, 5, 12, 16, 3), 112, dtype=np.uint8),
                "future_t_s": np.tile([3., 4., 5., 6., 7.], (4, 1)), "future_valid": np.ones((4, 5), bool),
                "terminal_rgb": np.full((4, 12, 16, 3), 64, dtype=np.uint8),
                "terminal_t_s": np.array([2.5, -1., -1., -1.]), "end_reason": [2, 0, 0, 0]}
    captured["future_valid"][0] = False
    captured["future_t_s"][0] = -1
    top = {**captured, "start_topdown_rgb": start, "future_topdown_rgb": captured["future_rgb"],
           "terminal_topdown_rgb": captured["terminal_rgb"]}
    cases = [{**top, "layout_seed": 11}, {**captured, "layout_seed": 12},
             {**top, "layout_seed": 13}, {**captured, "layout_seed": 14}]
    replays = []

    def replay(seed, difficulty, maneuver_seed, *, size, topdown):
        replays.append((seed, difficulty, maneuver_seed, size, topdown))
        return {**top, "layout_seed": seed}

    monkeypatch.setattr(evaluation, "branch_case", replay)
    scored = {"pair_indices": [[0, 1], [1, 2]], "cases": [
        {"layout_seed": 12, "maneuver_seed": 10, "match": [[-1., .5], [-1., 1.], [-1., 0.]]}]}
    recordings = gallery.write(unit, cases, scored)
    assert replays == [(12, .5, 10, (16, 12), True)]
    assert [row["path"] for row in recordings] == [f"recordings/case-{i:02d}.gif" for i in (1, 2, 3)]
    assert not list(unit.rglob(".plan23-clip-*"))
    with Image.open(unit / recordings[1]["path"]) as gif:
        assert gif.n_frames > 3 and gif.width == 4 * 184
    assert [frame[0] for frame in gallery._observations(top, 0, 2.)] == [0., .5]

    first = unit / recordings[0]["path"]
    saved_bytes = first.read_bytes()
    monkeypatch.setattr(evaluation, "branch_case", lambda *args, **kwargs: {**top, "end_reason": [0] * 4})
    with pytest.raises(ValueError, match="disagrees with scored branch case"):
        gallery.write(unit, cases, scored)
    assert first.read_bytes() == saved_bytes
    assert not list(unit.rglob(".plan23-clip-*"))

    _seal(root, "branch-core", recordings=recordings)
    report.render(root, target)
    assert "run/units/branch-core/recordings/case-01.gif" in target.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="sealed unit"):
        gallery.write(unit, cases, scored)
