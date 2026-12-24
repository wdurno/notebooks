import base64

import nbformat
import pytest

from mnist_experiment.elfving_representations import PROTOCOL, report
from test_elfving_representations_analysis import record


def test_publish_static_report_with_live_status_and_committed_audit(tmp_path, monkeypatch):
    calls = []
    analyze = report.analyze

    def spy(records, **kwargs):
        calls.append(kwargs)
        return analyze(records, **kwargs)

    monkeypatch.setattr(report, "analyze", spy)
    records = [record("A"), record("E")]
    records[0]["diagnostics"] = None
    diagnostic = dict(invariance_mse=.3, gap_mse=.4, gap_gain=.7, rank=54, effective_rank=31.,
                      refit=[dict(grids=128, mse=1.2)], orthogonal_energy=.2, gap_reconstruction=.1)
    records[1]["diagnostics"] = {"representation": {"initial": {"nominal": diagnostic},
                                                    "endpoint": {"blurred": diagnostic}}}
    example = tmp_path / "corner.png"
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jN4sAAAAASUVORK5CYII=")
    example.write_bytes(png)
    development = dict(selected={"E": .2}, horizon=30, candidates=[dict(
        arm="E", strength=.2, risk=4.7, retention_gap=.15, absolute_old_gap=.11, violation=.05,
        horizon=30, pairs=2, init_seconds=60)])
    pilot = dict(example_png=example, cadence=2, epsilon=1e-6, forecast_hours=17,
                 aux_init_seconds=54, baseline_init_seconds=31, path_seconds=800, prefix_fraction=.33,
                 numerical={"residual": 1e-12})
    path = tmp_path / "report.ipynb"
    output = report.render(path, dict(phase="fresh", warnings=["Example warning"], forecast_hours=7.1, remaining_hours=18.2,
                           planned_fresh_blocks=8, completed_paths=3, planned_units=56, novel_count=31,
                           current="current-path"), records, development=development, pilot=pilot)
    assert output == {"notebook": str(path), "protocol": PROTOCOL}
    assert calls == [dict(partial=True, draws=200)]
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    assert all(c.cell_type == "markdown" for c in book.cells)
    cells = {c.id: c for c in book.cells}
    top = cells["plan21-status"].source
    assert all(s in top for s in ("Partial evidence", "Example warning", "3 / 56", "0 / 8", "7.1", "31", "current-path"))
    assert "**remaining forecast (hours):** 7.1; **hours left under cap:** 18.2" in top
    assert [c.id for c in book.cells[:3]] == ["plan21-status", "plan21-conditions", "plan21-design"]
    conditions = cells["plan21-conditions"].source
    for arm, label in report.LABELS.items():
        assert f"| **{arm}** | {label} |" in conditions
    assert "switched off before continual learning" in conditions
    assert "not a no-FD control" in conditions
    assert "E vs D" in conditions and "F vs G" in conditions
    assert base64.b64decode(cells["plan21-example"].attachments["example.png"]["image/png"]) == png
    assert "E: 0.2" in cells["plan21-development"].source
    assert "1e-12" in cells["plan21-pilot"].source
    assert "128: 1.2" in cells["plan21-audits"].source
    assert "F decomposition" not in cells["plan21-effects"].source
    assert "already" not in cells["plan21-efficiency"].source.lower()
    assert "S = f/q" in cells["plan21-efficiency"].source
    assert "Dotted lines mark the reference arm's final held-out novel loss." in cells["plan21-inverses"].source
    assert "robotic action returns" in cells["plan21-conclusion"].source
    assert not list(tmp_path.glob("*.tmp"))


def test_final_report_draw_count_and_failed_publication_leave_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "report.ipynb"
    report.render(path, {}, [])
    old = path.read_bytes()
    calls = []
    analyze = report.analyze

    def spy(records, **kwargs):
        calls.append(kwargs)
        return analyze(records, **kwargs)

    def interrupt(*args):
        raise OSError("publish interrupted")

    monkeypatch.setattr(report, "analyze", spy)
    monkeypatch.setattr(report.os, "replace", interrupt)
    with pytest.raises(OSError, match="publish interrupted"):
        report.render(path, {"partial": False}, [])
    assert calls == [dict(partial=False, draws=2000)]
    assert path.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="requires|metrics|required"):
        report.render(path, {}, [dict(record("A"), metrics=[])])
    assert path.read_bytes() == old
