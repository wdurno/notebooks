import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mathematical_art.fisher_geometry import terrain_render as render
from mathematical_art.fisher_geometry.reconstruction import ReconstructionResult


def _edges(x):
    return ((x[:, :-1], x[:, 1:]), (x[:-1], x[1:]),
            (x[:-1, :-1], x[1:, 1:]), (x[:-1, 1:], x[1:, :-1]))


def _chart_mesh(rows=5, cols=6, *, bend=0.):
    grid = np.stack(np.meshgrid(np.linspace(-.7, 1., rows), np.linspace(-1., .8, cols),
                                indexing="ij"), axis=-1)
    linear = np.array([[.2, 1.5], [1.1, .43]])

    def lift(p):
        x, y = np.moveaxis(p, -1, 0)
        return np.concatenate((p @ linear + [.7, -.3], (bend * x * y)[..., None]), axis=-1)

    def metric(p):
        derivative = bend * p[..., ::-1]
        return linear @ linear.T + derivative[..., :, None] * derivative[..., None, :]

    def arc(a, b):
        nodes, weights = np.polynomial.legendre.leggauss(5)
        delta = b - a
        sample = a[..., None, :] + delta[..., None, :] * (nodes[:, None] + 1.) / 2.
        return np.sqrt(np.einsum("...i,...kij,...j->...k", delta, metric(sample), delta)) @ (weights / 2.)

    features = lift(grid)
    mid = (grid[:-1, :-1] + grid[1:, 1:]) / 2.
    rr, cc = np.array([0, rows - 2]), np.array([0, cols - 2])
    w = np.array([[.57, .31, .12], [.11, .32, .57]])
    tri = np.stack((grid[rr, cc], grid[rr, cc + 1], grid[rr + 1, cc + 1]), axis=-2)
    interior = w @ tri
    return render.TerrainMesh(features, np.ones((rows, cols), bool), np.ones(mid.shape[:2], bool),
                              grid, np.zeros((rows, cols)), *(arc(a, b) for a, b in _edges(grid)),
                              metric(mid), rr, cc, w, arc(interior[:, 0], interior[:, 1]))


def _frame(mesh):
    recorded = mesh.features[mesh.mask]
    return render.fit_projection_frame(recorded, recorded.mean(axis=0), np.eye(recorded.shape[-1])[:, :2])


def test_shared_frame_preserves_chart_pc_signs_and_projects_actual_predictions():
    origin = np.array([.9, -.4, .5, 1.])
    axes = np.eye(4)[:, :2] * [-1., 1.]
    trail = origin + np.array([[3, 0, 0, 0], [-3, 0, 0, 0], [0, 2, 0, 0],
                               [0, -2, 0, 0], [0, 0, -1, 0], [0, 0, 1, 0]])
    base = _chart_mesh()
    q = np.concatenate((origin[:3] + base.features, (2. * base.grid[..., 0] + origin[3])[..., None]), axis=-1)
    surface = replace(base, features=q)
    pc3 = render.fit_projection_frame(trail, origin, axes, surfaces=[surface])
    residual = render.fit_projection_frame(trail[::-1], origin, axes, surfaces=[surface], method="residual")
    assert_array_equal(pc3.basis[:, :2], axes)
    assert_array_equal(residual.basis[:, :2], axes)
    assert_allclose(pc3.basis[:, 2], [0, 0, 1, 0], atol=1e-14)
    assert residual.basis[3, 2] > .98
    assert_allclose(residual.basis.T @ residual.basis, np.eye(3), atol=1e-14)
    assert_allclose(pc3.project(q)[..., :2], (q - origin) @ axes)
    assert not np.allclose(pc3.project(q)[..., :2], surface.grid)
    assert pc3.metrics["step_fraction"] == pytest.approx(1.)
    alternatives = pc3.metrics["alternatives"]
    assert alternatives["residual"]["surface_residual_fraction"][0] > alternatives["pc3"]["surface_residual_fraction"][0]
    rank_two = render.fit_projection_frame(trail[:4], origin, axes)
    assert not rank_two.metrics["third_axis_identified"]
    assert_allclose(rank_two.basis.T @ rank_two.basis, np.eye(3), atol=1e-14)


def test_flat_patch_npz_payload_and_refinement(tmp_path):
    base, fine = _chart_mesh(), _chart_mesh(rows=9, cols=11)
    source = tmp_path / "patch.npz"
    np.savez(source, **vars(base), support=base.mask)
    mesh = render.TerrainMesh.from_npz(source)
    result = render.fit_terrain(mesh, _frame(mesh), refined=fine, max_iterations=4)
    assert [v.bending_weight for v in result.candidates] == list(render.BENDING_WEIGHTS)
    assert result.selected is not None
    assert result.refined.selected.bending_weight == result.selected.bending_weight
    for view in (result.projection, *result.candidates, result.refined.selected):
        assert view.face_mask.all()
        assert view.metrics["fold_screen"]["complete"]
        assert view.metrics["fold_screen"]["nonadjacent_intersections"] == 0
        assert view.metrics["creases_over_90_degrees"] == 0
        assert_allclose(view.axis_angle_error_degrees, 0., atol=1e-10)
        for error in view.relative_errors.values():
            assert_allclose(error, 0., atol=5e-13)
    for view in (result.projection, result.selected, result.refined.selected):
        assert_allclose(view.interior_relative_errors, 0., atol=5e-13)
    assert sum(v.interior_relative_errors is not None for v in result.candidates) == 1
    output = tmp_path / "render.npz"
    np.savez_compressed(output, **result.arrays())
    with np.load(output) as saved:
        assert_allclose(saved["candidate_3_distance_other"], mesh.length_other)
        assert_array_equal(saved["refined_candidate_0_face_mask"], result.refined.selected.face_mask)
    json.dumps(result.metrics, allow_nan=False)
    json.dumps(_frame(mesh).metrics, allow_nan=False)


def test_curved_patch_runs_bounded_sparse_iterations_with_heartbeats():
    mesh = _chart_mesh(rows=41, cols=41, bend=.27)
    original = mesh.features.copy()
    beats = []
    result = render.fit_terrain(mesh, _frame(mesh), max_iterations=1, heartbeat=beats.append)
    for view in result.candidates:
        fit = view.metrics["solver"]
        assert fit["coarsened"]
        assert [s["name"] for s in fit["starts"]] == ["initial", "flat"]
        assert fit["fine"]["iterations"] <= 1
        assert fit["rms_relative"] < .05
    iterations = sum(sum(s["iterations"] for s in v.metrics["solver"]["starts"])
                     + v.metrics["solver"]["fine"]["iterations"] for v in result.candidates)
    assert iterations == sum("iteration" in line for line in beats) > 0
    assert (abs(result.projection.interior_relative_errors) > 0).all()
    assert_array_equal(mesh.features, original)


def test_selection_favors_crease_suppression_without_using_held_out_lengths(monkeypatch):
    base = _chart_mesh(2, 3)
    folded = np.stack(np.meshgrid([0., 1., .2], [0., 1.]), axis=-1)
    folded = np.concatenate((folded, np.broadcast_to([0., 0., .4], (2, 3))[..., None]), axis=-1)
    flat = np.stack(np.meshgrid([0., 1., 1. + np.hypot(.8, .4)], [0., 1.]), axis=-1)
    flat = 1.2 * np.pad(flat, ((0, 0), (0, 0), (0, 1)))
    lengths = {f"length_{k}": np.linalg.norm(b - a, axis=-1)
               for k, (a, b) in zip(("h", "v", "d", "other"), _edges(folded))}
    mesh = replace(base, features=folded, **lengths)
    frame = _frame(mesh)

    def fake_fit(h, v, d, *, bending_weight, **kwargs):
        for actual, expected in zip((h, v, d), (mesh.length_h, mesh.length_v, mesh.length_d)):
            assert_allclose(actual, expected)
        return ReconstructionResult(flat if bending_weight == .5 else folded,
                                    {"bending_weight": bending_weight}, {}, np.zeros((2, 3), int))

    monkeypatch.setattr(render, "reconstruct", fake_fit)
    first = render.fit_terrain(mesh, frame)
    second = render.fit_terrain(replace(mesh, length_other=5. * mesh.length_other,
                                        interior_length=2. * mesh.interior_length), frame)
    assert first.selected_index == second.selected_index == 3
    assert first.best_local_index == second.best_local_index == 0
    assert first.best_local.metrics["held_out_length"]["p95"] == pytest.approx(0.)
    assert first.selected.metrics["held_out_length"]["p95"] == pytest.approx(.2)
    assert second.selected.metrics["held_out_length"]["p95"] == pytest.approx(.76)
    assert first.best_local.crease_angles_degrees["v"][0, 1] > 90.
    assert_allclose(first.best_local.crease_angles_degrees["d"], 0.)
    assert first.selected.metrics["creases_over_90_degrees"] == 0
    assert first.metrics["selected_minus_best_local"]["fitted_length"]["p95"] == pytest.approx(.2)


def test_nonadjacent_intersections_exclude_shared_vertices_and_detect_coplanar_overlap():
    tri = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]],
                    [[.4, .2, -1.], [.4, .2, 1.], [.4, 2., 0.]],
                    [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]])
    ids = np.array([[0, 1, 2], [3, 4, 5], [0, 6, 7]])
    normal = render._triangle_normals(tri)
    full = render._intersection_screen(tri, ids, normal, np.zeros(3, int), 100)
    assert full["transverse_intersections"] == 2
    assert full["coplanar_overlaps"] == 0
    ids[2, 0] = 8
    full = render._intersection_screen(tri, ids, normal, np.zeros(3, int), 100)
    assert full["coplanar_overlaps"] == 1
    separated = render._intersection_screen(tri, ids, normal, np.array([0, 1, 2]), 100)
    assert separated["nonadjacent_intersections"] == 0
    capped = render._intersection_screen(tri, ids, normal, np.zeros(3, int), 1)
    assert capped["broadphase_pairs"] == 1
    assert not capped["complete"]


def test_masks_exclude_edges_invalid_cells_and_unsupported_interior():
    mesh = _chart_mesh()
    mask = mesh.mask.copy()
    mask[:, 2] = False
    cells = mesh.cell_mask & mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    cells[0, 0] = False
    mesh = replace(mesh, mask=mask, cell_mask=cells)
    result = render.fit_terrain(mesh, _frame(mesh), max_iterations=2)
    assert result.selected.metrics["solver"]["component_count"] == 2
    assert_array_equal(result.selected.component_labels[:, 2], -1)
    assert not result.projection.face_mask[~cells].any()
    assert np.isnan(result.selected.relative_errors["other"][~cells]).all()
    assert np.isnan(result.selected.interior_relative_errors[0])
    assert_allclose(result.selected.interior_relative_errors[1], 0., atol=1e-13)
    empty = replace(mesh, length_d=np.zeros_like(mesh.length_d))
    result = render.fit_terrain(empty, _frame(empty), max_iterations=1)
    assert result.selected is result.best_local is None
    assert not result.projection.face_mask.any()
    assert result.arrays()["selected_index"] == -1


def test_bad_patch_fails_before_fit():
    mesh = _chart_mesh()
    with pytest.raises(ValueError, match="missing grid"):
        render.TerrainMesh.from_npz({k: v for k, v in vars(mesh).items() if k != "grid"})
    with pytest.raises(ValueError, match="positive definite"):
        replace(mesh, midpoint_g=-mesh.midpoint_g)
    with pytest.raises(ValueError, match="barycentric"):
        replace(mesh, interior_weights=mesh.interior_weights * 2.)
    with pytest.raises(ValueError, match="finer grid"):
        render.fit_terrain(mesh, _frame(mesh), refined=mesh)
