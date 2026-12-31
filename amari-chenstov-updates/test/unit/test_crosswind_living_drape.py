import numpy as np

from mathematical_art.living_drape import follow_mesh


def grid(rows, cols):
    return np.moveaxis(np.indices((rows, cols), dtype=float), 0, -1)


def test_split_at_diagonal_prevents_off_surface_chord():
    uv = grid(2, 2)
    vertices = np.dstack((uv, uv[..., 0]*uv[..., 1]))
    trail = follow_mesh(vertices, uv, np.ones((1, 1), bool), np.ones((2, 2), bool),
                        [[.75, .25], [.25, .75]], {"times": [0., 1.], "role": "learner"})
    np.testing.assert_allclose(trail["points"], [[.75, .25, .25], [.5, .5, .5], [.25, .75, .25]])
    assert trail["times"] == [0., .5, 1.]
    assert trail["sampleTimes"] == [0., 1.]
    assert trail["breaks"] == []


def test_invalid_cell_break_and_margin_fading():
    uv = grid(4, 2)
    vertices = np.dstack((uv, np.zeros(uv.shape[:2])))
    support = np.ones((4, 2), bool)
    support[-1] = False
    trail = follow_mesh(vertices, uv, np.array([[True], [False], [True]]), support,
                        [[.2, .4], [2.8, .4]], {"times": [0., 1.], "role": "fluid"})
    boundary, = trail["breaks"]
    assert trail["points"][boundary-1][0] == 1.
    assert trail["points"][boundary][0] == 2.
    assert not any(trail["extrapolated"][:boundary]) and any(trail["extrapolated"][boundary:])
    assert trail["hideInGaps"] and trail["hideAfterEnd"]


def test_path_breaks_outside_the_mesh_without_clamping():
    uv = grid(2, 2)
    vertices = np.dstack((uv, np.zeros(uv.shape[:2])))
    trail = follow_mesh(vertices, uv, np.ones((1, 1), bool), np.ones((2, 2), bool),
                        [[-1., .25], [.5, .25], [2., .25]], {"times": [0., .5, 1.]})
    assert trail["times"][0] > 0 and trail["times"][-1] < 1
    assert trail["coverage"] == {"valid": 1, "eligible": 3}
    np.testing.assert_allclose(np.asarray(trail["points"])[[0, -1], 0], [0., 1.])
