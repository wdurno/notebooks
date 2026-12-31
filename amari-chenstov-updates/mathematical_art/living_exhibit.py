"""Assemble the measured Living Terrain scenes without training or fitting."""

from copy import deepcopy

import numpy as np

from src.artifacts import _atomic_write_json
from .campaign_state import file_hash, read
from .scenes import track, validate
from .terrain_exhibit import PERIODS, _metric_route


def diagonal_stats(vertices, lengths, eligible, cells):
    chord = np.linalg.norm(vertices[1:, :-1]-vertices[:-1, 1:], axis=-1)
    valid = cells & np.isfinite(chord) & np.isfinite(lengths) & (lengths > 0.)
    error = np.divide(chord, lengths, out=np.zeros_like(chord), where=valid)-1.

    def get(mask, total):
        errors = np.abs(error[mask])
        return {"median": float(np.median(errors)) if len(errors) else None,
                "p95": float(np.quantile(errors, .95)) if len(errors) else None,
                "valid": int(mask.sum()), "eligible": int(total)}

    return get(eligible & valid, eligible.sum()), get(valid, valid.size), (
        np.where(eligible & valid, np.abs(error), np.nan))


def retention(values, basis):
    def frac(v):
        d = (v*v).sum()
        return float(((v@basis)**2).sum()/d) if d else None
    return {"offsets": frac(values-values[-1]), "steps": frac(np.diff(values, axis=0))}


def reference_errors(gold, a, b):
    n = min(len(gold), len(a), len(b))
    scale = float(np.sqrt(np.mean(np.sum((gold[:n]-gold[0])**2, axis=1))))
    distances = np.linalg.norm(a[:n]-b[:n], axis=1)
    values = [float(np.sqrt(np.mean(distances**2))), float(np.quantile(distances, .95)),
              float(distances[-1]), float(np.max(distances[:min(26, n)]))]
    keys = ("rms", "p95", "endpoint", "first_25_max")
    return {"updates": n-1, "scale": scale, "raw": dict(zip(keys, values)),
            "relative": dict(zip(keys, (v/scale if scale > 1e-12 else None for v in values)))}


def qualify(gold, diagnostic, paths, *, expected_ticks):
    pairs = {"batch": ("coarse", "medium"), "step": ("medium", "fine"),
             "repeat": ("fine", "repeat")}
    checks = {}
    for name, (a, b) in pairs.items():
        if a in paths and b in paths:
            checks[name] = {bank: reference_errors(target, paths[a][idx], paths[b][idx])
                            for idx, (bank, target) in enumerate((
                                ("film", gold), ("diagnostic", diagnostic)))}
    pass_checks = (len(checks) == len(pairs)
                   and all(s["updates"] == expected_ticks and s["relative"]["rms"] is not None
                           and s["relative"]["rms"] < .05 and s["relative"]["p95"] < .10
                           for pair in checks.values() for s in pair.values()))
    return {"checks": checks, "label": "Estimated fluid flow" if pass_checks else
            "Estimated mean-dynamics reference", "qualified": pass_checks}


def new_scene(base_packet, run_id, period, stop, label, method, patch, view, fit, blocked,
              white, white_label, white_meta, respect_metric, dependencies):
    cutoff = PERIODS[period]
    data = deepcopy(base_packet)
    with np.load(patch, allow_pickle=False) as p:
        grid, mask, cells, support, curvature, lengths = (p[k].copy() for k in
            ("grid", "mask", "cell_mask", "support", "curvature", "length_other"))
    with np.load(view, allow_pickle=False) as p:
        vertices, shown_cells = p[method], p[method+"_cells"]
        origin, basis = p["origin"], p["basis"]
    with np.load(fit, allow_pickle=False) as p:
        gold, cyan, coords, mean, axes = (p[k] for k in ("gold", "cyan", "coords", "mean", "axes"))
    mask &= np.isfinite(vertices).all(-1)
    cells &= shown_cells & mask[:-1, :-1] & mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:]
    eligible = support[:-1, :-1] & support[1:, 1:] & support[1:, :-1] & support[:-1, 1:]
    fidelity, full, errors = diagonal_stats(vertices, lengths, eligible, cells)
    fidelity["reconstruction"] = blocked["film"]["relative_to_training_mean"]
    span = f"First {cutoff} updates" if period == "acquisition" else "All 1,000 updates"
    white = white[:cutoff+1] if white is not None else None
    white_clock = np.arange(len(white))/cutoff if white is not None else None
    actual = method == "projection"
    routes = {}
    if actual:
        tracks = [track((gold-origin)@basis, "Recorded learner")]
        if white is not None and len(white) >= 2:
            tracks.append(track((white-origin)@basis, white_label, "fluid", times=white_clock))
            tracks[-1]["hideAfterEnd"] = True
        tracks.append(track((cyan-origin)@basis, "Independent learner", "replica", opacity=.35))
    else:
        tracks = []
        for points, name, color, role in (
            (coords, "Fitted learner route", "#e4c99a", "learner"),
            (None if white is None else (white-mean)@axes, "Fitted reference route", "#d6e4e7", "fluid"),
        ):
            if points is None:
                continue
            ids, xyz = _metric_route(vertices, grid, cells & eligible, points)
            routes[role] = {"valid": len(ids), "eligible": len(points)}
            if len(ids) >= 2:
                entry = track(xyz, name, role, times=ids/cutoff)
                entry.update(color=color, breaks=(np.flatnonzero(np.diff(ids) > 1)+1).tolist(),
                             hideAfterEnd=True)
                tracks.append(entry)
    data.update(title="Free Flight: The Living Terrain", subtitle=f"{span} / {label}",
                tracks=tracks, vertices=np.where(mask[..., None], vertices, 0.).reshape(-1, 3).tolist(),
                shape=list(mask.shape), clockTimes=np.linspace(0., 1., cutoff+1).tolist(),
                surfaceMask=mask.tolist(), surfaceCellMask=cells.tolist(), surfaceSupport=support.tolist(),
                surfaceCurvature=np.where(mask & np.isfinite(curvature), curvature, None).tolist(),
                fidelity=fidelity, captions=[])
    data["meta"].update(sceneKey="living-terrain", phase="9", campaign=run_id, period=period,
                        detail=stop, rendering=method, source_units=dependencies)
    text = ("Imagine a landscape of possible ways to fly. The detail slider changes the fit "
            "without changing the observations. Hide both trails to see the terrain on its own.")
    plan = ("Gold is the recorded learner. White starts at the same initialization and "
            "follows a separately estimated training drift, including the critic and Adam's "
            "memory of gradient means and squares. Separation is not a confidence band.")
    clock_text = f" Reference: {white_label}."
    if white_meta:
        clock_text += f" {white_meta['J']} batches per drift, step {white_meta['h']:g} update units."
    if white is None:
        clock_text += " No reference is available in this view."
    elif len(white) <= cutoff:
        clock_text += f" The measured reference ends at update {len(white)-1:,}."
    mapped = ("Projection retains each recorded policy's position in three fixed prediction coordinates. "
              "Paths may leave the fitted terrain. The drawing can shorten local lengths."
              if actual else
              "This drawing fits local distances. Its neutral routes are fitted surrogates, not the "
              "actual policy locations. Routes are shown only on regular cells inside the observed hull.")
    extra = (" No qualified unfolding is available for this stop." if not respect_metric else "")
    data["description"] = text
    data["descriptionSections"] = [
        {"heading": "What you are seeing", "text": text},
        {"heading": "Two learning paths", "text": plan+clock_text},
        {"heading": data["projection"], "text": mapped+extra},
        {"heading": "Geometry fidelity", "text": "Reconstruction is measured on omitted blocks "
         "of recorded policies. Distortion measures 3D length error on unused diagonals in "
         "the supported interior. Faded geometry lies beyond the hull of observed coordinates; "
         "the hull itself can contain holes in observation coverage."},
    ]
    validate(data)
    return data, {"fidelity": fidelity, "whole_grid": full, "routes": routes,
                  "gold_retention": retention(gold, basis), "white_retention": (
                      retention(white, basis) if white is not None and len(white) >= 2 else None),
                  "patch": file_hash(patch), "display": file_hash(view)}, errors
