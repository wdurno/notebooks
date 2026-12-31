"""A path-local policy surface, measured before any 3D rendering."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import torch

from .endpoint import PredictionJacobian, prediction_svd


def _points(feature, weights, *, directions=(), block=24):
    x = torch.from_numpy(np.ascontiguousarray(weights))
    with torch.no_grad():
        if not directions:
            return torch.cat([torch.vmap(feature)(v) for v in x.split(block)]).numpy()
        def directional(p, *ds):
            return tuple(torch.func.jvp(feature, (p,), (d,))[1] for d in ds)
        args = [x, *(torch.from_numpy(np.ascontiguousarray(d)) for d in directions)]
        batches = zip(*(p.split(block) for p in args))
        return tuple(torch.cat(out).numpy()
                     for out in zip(*(torch.vmap(directional)(*v) for v in batches)))


def smoothing(feature, weights, original, scales):
    """Pick a modest trend from the measured path, not from its projection."""
    step = np.linalg.norm(np.diff(original, axis=0), axis=1)
    budget = max(4*np.median(step), .10*np.linalg.norm(original[-1]-original[0]))
    results = []
    for s in scales:
        center = gaussian_filter1d(weights, s, axis=0, mode="nearest")
        center[[0, -1]] = weights[[0, -1]]
        z = _points(feature, center)
        error = np.linalg.norm(z-original, axis=1)
        results.append((center, z, {"span": s, "length": float(np.linalg.norm(
            np.diff(z, axis=0), axis=1).sum()), "offset_p95": float(np.quantile(error, .95)),
            "offset_max": float(error.max())}))
    eligible = [v for v in results if v[2]["offset_p95"] <= budget]
    center, z, chosen = min(eligible or results[:1], key=lambda v: v[2]["length"])
    return center, z, {"selected": chosen["span"], "offset_budget": float(budget),
                       "candidates": [v[2] for v in results]}


def _perpendicular(u, targets):
    """Orthogonal complement in the supported coordinates."""
    a = targets @ u
    _, s, vh = np.linalg.svd(a, full_matrices=False)
    keep = (s > max(1e-12, (s[0] if len(s) else 0)*1e-7))
    return np.eye(a.shape[1]) - vh[keep].T @ vh[keep]


def transverse(feature, q, z, *, smooth, stride, rank, seed, heartbeat):
    """Sample supported subspaces; align, lift, and correct at every saved row."""
    t = np.arange(len(q), dtype=float)
    incoming = np.vstack([q[1]-q[0], np.diff(q, axis=0)])
    outgoing = np.vstack([np.diff(q, axis=0), q[-1]-q[-2]])
    if smooth:
        incoming = outgoing = CubicSpline(t, q)(t, 1)
    tangents = _points(feature, q, directions=(incoming, outgoing))
    targets = np.stack(tangents, axis=1)
    anchors = np.unique(np.r_[np.arange(0, len(q), stride), len(q)-1])
    vectors, support, residuals, alignments = [], [], [], []
    prior = None
    for i in anchors:
        jac = PredictionJacobian(feature, torch.from_numpy(q[i]))
        svd = prediction_svd(jac, rank, oversample=5, power_iterations=1,
                             rtol=1e-4, seed=seed)
        u = svd.left.numpy()
        plane = _perpendicular(u, targets[i])
        window = z[max(0, i-stride):i+stride+1]
        motion = (np.diff(window, axis=0) @ u) @ plane
        residuals.append(float(svd.forward_residual.max()) if len(u.T) else 1.)
        support.append(int(round(np.trace(plane))))
        if support[-1] < 1:
            vectors.append(np.zeros(q.shape[1]))
            alignments.append(None)
            prior = None
            continue
        covariance = motion.T @ motion
        magnitude = float(np.trace(covariance))
        projected = np.zeros(len(u.T)) if prior is None else plane @ (u.T @ prior)
        if np.linalg.norm(projected) > 1e-8:
            # The previous orientation carries more weight than a noisy local tie.
            covariance += (.65*magnitude + 1e-12)*np.outer(projected, projected)
        _, modes = np.linalg.eigh(covariance + 1e-14*plane)
        r = plane @ modes[:, -1]
        if np.linalg.norm(r) < 1e-8:
            r = np.linalg.eigh(plane)[1][:, -1]
        r /= np.linalg.norm(r)
        image = u @ r
        if (np.dot(image, prior) if prior is not None else image[np.argmax(abs(image))]) < 0:
            r, image = -r, -image
        alignments.append(float(np.dot(image, prior)) if prior is not None else None)
        prior = image
        vectors.append(svd.right.numpy() @ (r / svd.singular.numpy()))
        heartbeat(f"Transverse frame at update {i:,}")
    b = np.column_stack([np.interp(t, anchors, column) for column in np.asarray(vectors).T])
    pushed = _points(feature, q, directions=(b,))[0]
    # Project each interpolated direction away from both one-sided tangents
    # in prediction space, then apply the same linear combination in weights.
    coef = np.linalg.pinv(targets.transpose(0, 2, 1), rcond=1e-6) @ pushed[..., None]
    coef = coef[..., 0]
    b -= coef[:, :1]*incoming + coef[:, 1:]*outgoing
    image = pushed - np.einsum("ni,nif->nf", coef, targets)
    norm = np.linalg.norm(image, axis=1)
    bracket = np.clip(np.searchsorted(anchors, t, side="right")-1, 0, len(anchors)-1)
    anchor_ok = np.asarray(support) > 0
    following = np.minimum(bracket+1, len(anchors)-1)
    valid = (norm > .05) & (np.linalg.norm(b, axis=1) < 500)
    valid &= anchor_ok[bracket] & ((t == anchors[bracket]) | anchor_ok[following])
    b = np.divide(b, norm[:, None], out=np.zeros_like(b), where=valid[:, None])
    image = _points(feature, q, directions=(b,))[0]
    orth = np.abs(np.einsum("nf,nif->ni", image, targets))
    speed = np.linalg.norm(targets, axis=-1)
    orth = np.divide(orth, speed, out=np.zeros_like(orth), where=speed > 1e-12)
    consecutive = np.einsum("nf,nf->n", image[1:], image[:-1])
    info = {"anchors": anchors.tolist(), "supported": support, "anchor_cosines": alignments,
            "forward_residual_max": max(residuals), "valid_rows": int(valid.sum()),
            "orthogonality_max": float(orth.max()),
            "unit_residual_max": float(np.max(np.abs(np.linalg.norm(image[valid], axis=1)-1),
                                              initial=0)),
            "neighbor_cosine_p05": float(np.quantile(consecutive, .05)),
            "lift_norm_max": float(np.linalg.norm(b, axis=1).max())}
    return b, valid, info


@dataclass
class Strip:
    feature: object
    q: np.ndarray
    b: np.ndarray
    smooth: bool

    def __post_init__(self):
        if self.smooth:
            t = np.arange(len(self.q))
            self.qs, self.bs = CubicSpline(t, self.q), CubicSpline(t, self.b)

    def weight_map(self, t, u):
        t, u = np.asarray(t), np.asarray(u)[..., None]
        if self.smooth:
            q, b, dq, db = self.qs(t), self.bs(t), self.qs(t, 1), self.bs(t, 1)
        else:
            i = np.clip(np.floor(t).astype(int), 0, len(self.q)-2)
            s = (t-i)[..., None]
            dq, db = self.q[i+1]-self.q[i], self.b[i+1]-self.b[i]
            q, b = self.q[i]+s*dq, self.b[i]+s*db
        return q+u*b, dq+u*db, b

    def evaluate(self, coordinates, *, derivatives=False):
        a = np.asarray(coordinates, dtype=float)
        size = a.shape[:-1]
        data = []
        # Bound both weight-map and autodiff memory.
        for chunk in np.array_split(a.reshape(-1, 2), max(1, (a.size//2 + 255)//256)):
            pos, dt, du = self.weight_map(*chunk.T)
            result = _points(self.feature, pos, directions=(dt, du) if derivatives else ())
            data.append(np.stack(result, axis=1) if derivatives else result)
        out = np.concatenate(data)
        return out.reshape(*size, *out.shape[1:])

    def edge_length(self, start, finish, order=2):
        shape = start.shape[:-1]
        a, b = start.reshape(-1, 2), finish.reshape(-1, 2)
        nodes, mass = np.polynomial.legendre.leggauss(order)
        result = []
        for lo in range(0, len(a), 256):
            x, diff = a[lo:lo+256], b[lo:lo+256]-a[lo:lo+256]
            # Stay on a single one-sided chart segment for each quadrature.
            length = np.zeros(len(x))
            for node, w in zip((nodes+1)/2, mass/2):
                p, dt, du = self.weight_map(*(x+node*diff).T)
                velocity = diff[:, :1]*dt + diff[:, 1:]*du
                dz = _points(self.feature, p, directions=(velocity,))[0]
                length += w*np.linalg.norm(dz, axis=1)
            result.extend(length)
        return np.asarray(result).reshape(shape)


def metric(d):
    return d @ d.swapaxes(-1, -2)


def gaussian_curvature(d, seconds):
    g = metric(d)
    finite = np.linalg.det(g) > 1e-13 * np.maximum(1e-16, g[..., 0, 0]*g[..., 1, 1])
    pinv = np.linalg.pinv(d, rcond=1e-6)
    normal = seconds - (seconds @ pinv) @ d
    tt, tu, uu = np.moveaxis(normal, -2, 0)
    num = np.einsum("...i,...i->...", tt, uu)-np.sum(tu**2, axis=-1)
    return np.divide(num, np.linalg.det(g), out=np.full_like(num, np.nan), where=finite)


def curvature_grid(strip, grid, derivatives, values, valid, heartbeat):
    # Observed knots carry two one-sided derivatives and no classical K.
    k = np.full(grid.shape[:2], np.nan)
    if not strip.smooth or len(grid) < 3:
        return k
    points = grid[1:-1]
    d, z = derivatives[1:-1], values[1:-1]
    for lo in range(0, len(points), 40):
        sl = slice(lo, lo+40)
        p, feature, geometric = points[sl], z[sl], d[sl]
        predictions = []
        for dt, du in ((.2, .001), (.1, .0005)):
            e, f = np.array([dt, 0]), np.array([0, du])
            yee = (strip.evaluate(p+e)+strip.evaluate(p-e)-2*feature)/(dt*dt)
            yff = (strip.evaluate(p+f)+strip.evaluate(p-f)-2*feature)/(du*du)
            yef = (strip.evaluate(p+e+f)+strip.evaluate(p-e-f)
                   -strip.evaluate(p-e+f)-strip.evaluate(p+e-f))/(4*dt*du)
            predictions.append(gaussian_curvature(geometric, np.stack([yee, yef, yff], axis=-2)))
        coarse, fine = predictions
        ok = valid[1:-1][sl] & (np.abs(coarse-fine) <= .05+.15*np.abs(fine))
        k[1:-1][sl] = np.where(ok, fine, np.nan)
        heartbeat(f"Curvature checked through update {min(len(grid)-2, lo+40):,}")
    return k
