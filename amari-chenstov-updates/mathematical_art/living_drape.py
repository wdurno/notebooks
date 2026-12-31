"""Draw policy coordinates on the sealed, triangulated Living Terrain."""

import numpy as np


def follow_mesh(vertices, grid, cells, support, coords, original):
    """Map the piecewise-linear chart path onto the displayed triangles."""
    shape = grid.shape[:2]
    extent = np.array(shape)-1
    origin = grid[0, 0]
    spacing = (grid[-1, -1]-origin)/extent
    lattice = np.moveaxis(np.indices(shape), 0, -1)
    if (np.any(spacing <= 0) or not np.allclose(grid, origin+lattice*spacing, atol=1e-10, rtol=0.)
            or vertices.shape != (*shape, 3) or cells.shape != tuple(extent)):
        raise ValueError("Surface trails require the original regular chart grid")
    xy = (np.asarray(coords)-origin)/spacing
    clock = np.asarray(original["times"])
    if xy.shape != (len(clock), 2) or not np.isfinite(xy).all():
        raise ValueError("Surface coordinates must match the saved trajectory clock")

    lines = (np.arange(shape[0]), np.arange(shape[1]), np.arange(-extent[1], shape[0]))
    xyz, times, outside, breaks = [], [], [], []
    accepted = set()
    tol = 1e-11

    for k, (a, b) in enumerate(zip(xy[:-1], xy[1:])):
        delta = b-a
        cuts = [0., 1.]
        # In grid-index coordinates, all rendered cell diagonals lie on x-y = integer.
        for start, move, line in zip((a[0], a[1], a[0]-a[1]),
                                     (delta[0], delta[1], delta[0]-delta[1]), lines):
            if abs(move) > tol:
                t = (line-start)/move
                cuts.extend(t[(t > tol) & (t < 1.-tol)])
        cuts.sort()
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if hi-lo <= tol:
                continue
            mid = a+(.5*(lo+hi))*delta
            if np.any(mid < -tol) or np.any(mid > extent+tol):
                continue
            row, col = np.clip(np.floor(mid).astype(int), 0, extent-1)
            if not cells[row, col]:
                continue
            base = np.array([row, col])
            cross = (row, col+1) if mid[1]-col >= mid[0]-row else (row+1, col)
            corners = ((row, col), cross, (row+1, col+1))
            tri = np.stack([vertices[i] for i in corners])
            extrapolated = not all(support[i] for i in corners)
            start, end = clock[k:k+2]
            for t in (lo, hi):
                time = start if t == 0 else end if t == 1 else start+t*(end-start)
                if t == 0 or t == 1:
                    accepted.add(float(time))
                if times and time-times[-1] <= 1e-13:
                    continue
                u, v = np.clip(a+t*delta-base, 0., 1.)
                point = np.array([1.-max(u, v), abs(u-v), min(u, v)])@tri
                if t == lo and times:
                    breaks.append(len(times))
                xyz.append(point.tolist())
                times.append(float(time))
                outside.append(extrapolated)
    if len(times) < 2:
        return None
    output = {key: original[key] for key in ("role", "label", "color", "opacity", "width") if key in original}
    output.update(points=xyz, times=times, breaks=breaks, extrapolated=outside, interpolate=True,
                  hideAfterEnd=True, hideInGaps=True, coverage={"valid": len(accepted), "eligible": len(clock)})
    if len(accepted) >= 2:
        output["sampleTimes"] = sorted(accepted)
    return output
