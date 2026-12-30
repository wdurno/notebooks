"""Serialize independent viewer bundles from scientific paths."""

from __future__ import annotations

import numpy as np


GOLD = "#ffd477"
WHITE = "#f3faff"
CYAN = "#80dbe8"
LAVENDER = "#c2a7ef"


def chart_mesh(geometry, lower, upper, count=35):
    a, b = (np.linspace(l, h, count) for l, h in zip(lower, upper))
    return geometry.lift(np.stack(np.meshgrid(a, b), axis=-1))


def track(points, label, role="learner", *, lift=None, times=None, opacity=None):
    points = np.asarray(points)
    if times is None:
        times = np.linspace(0., 1., len(points))
    times = np.asarray(times)
    accepted_times = times
    if lift is not None:
        # Subdivide in the adapter chart, preserving every recorded sample.
        if 1 < len(points) < 800:
            fine = np.unique(np.r_[np.linspace(times[0], times[-1], 801), times])
            points = np.column_stack([np.interp(fine, times, axis) for axis in points.T])
            times = fine
        points = lift(points)
    colors = {"learner": GOLD, "teacher": WHITE, "fluid": WHITE,
              "replica": CYAN, "population": LAVENDER}
    result = {"label": label, "color": colors[role], "role": role,
              "sampleTimes": accepted_times.tolist(), "interpolate": True,
              "points": points.tolist(), "times": times.tolist()}
    if opacity is not None:
        result["opacity"] = opacity
    return result


def scene(title, subtitle, description, mesh, tracks, seconds, meta, *,
          inset=None, contour=None, projection="Exact Fisher surface"):
    mesh = np.asarray(mesh)
    data = {
        "schema": 1, "title": title, "subtitle": subtitle, "description": description,
        "projection": projection, "vertices": mesh.reshape(-1, 3).tolist(),
        "shape": list(mesh.shape[:2]), "tracks": tracks, "duration": seconds,
        "up": [0, 0, 1], "intro": .10*seconds, "hold": .13*seconds,
        "meta": meta,
    }
    if inset is not None:
        data["inset"] = inset
    if contour is not None:
        data["contour"] = contour
    validate(data)
    return data


def validate(data):
    if data["schema"] != 1 or not 2 <= data["duration"] <= 30:
        raise ValueError("unsupported scene schema or duration")
    vertices = np.asarray(data["vertices"])
    if not np.isfinite(vertices).all() or vertices.shape != (np.prod(data["shape"]), 3):
        raise ValueError("invalid mesh")
    for t in data["tracks"]:
        times, positions = np.asarray(t["times"]), np.asarray(t["points"])
        if (len(times) < 2 or positions.shape != (len(times), 3) or not np.isfinite(positions).all()
                or not np.isfinite(times).all()
                or times[0] < 0 or times[-1] > 1 or not np.all(np.diff(times) > 0)):
            raise ValueError(f"invalid sampled path {t['label']}")
        accepted = np.asarray(t.get("sampleTimes", times))
        if ((len(accepted) < 2) or (np.diff(accepted) <= 0).any()
                or not np.isin(accepted, times).all()):
            raise ValueError(f"accepted path samples missing from displayed path {t['label']}")


def technical_scene():
    axis = np.linspace(-1.4, 1.4, 39)
    a, b = np.meshgrid(axis, axis)
    t = np.linspace(0., 1., 81)
    curve = 1.35*np.exp(-1.6*t)[:, None]*np.c_[np.cos(8*t+2), np.sin(8*t+2)]
    return scene(
        "Crosswind", "A moving proof", "Synthetic commissioning fixture; not a policy run.",
        np.stack([a, b, .6*a*b], axis=-1),
        [track(np.c_[curve, .6*curve[:, 0]*curve[:, 1]], "Fixture path")],
        2, {"method": "synthetic fixture", "clock": "normalized preview"},
        projection="Saddle fixture",
    )
