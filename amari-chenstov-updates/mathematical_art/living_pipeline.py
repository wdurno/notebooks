"""Measure the multiscale surfaces, assemble the gallery, and validate offline."""

import os
import sys

import numpy as np

from src.artifacts import _atomic_write_bytes, _atomic_write_json
from .campaign_state import file_hash, read, stamp
from .living_exhibit import new_scene
from .terrain_exhibit import METHODS, PERIODS
from .terrain_run import _check_process


def _figures(path, rows, packets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8, 5), layout="constrained")
    for period, (ax, bx) in zip(PERIODS, axes):
        for method, color in zip(METHODS, ("#a96628", "#20777c")):
            subset = [r for r in rows if r["period"] == period and r["method"] == method
                      and r["detail"] != "affine"]
            bx.plot([r["edf"] for r in subset], [r["fidelity"]["p95"] for r in subset],
                    color=color, marker=".", label=method.title())
            if method == "projection":
                ax.plot([r["edf"] for r in subset], [r["fidelity"]["reconstruction"] for r in subset],
                        color="#20777c", marker=".", label="Primary bank")
                ax.plot([r["edf"] for r in subset], [r["diagnostic_reconstruction"] for r in subset],
                        color="#59618c", ls="--", marker=".", label="Diagnostic bank")
        for a, title, y in ((ax, "Blocked reconstruction", "Prediction error reduced"),
                            (bx, "Local length distortion", "95th-percentile error")):
            a.set(title=f"{period.title()}: {title}", xlabel="Effective degrees of freedom", ylabel=y)
            a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            a.spines[["top", "right"]].set_visible(False)
            a.legend(frameon=False, fontsize=8)
    fig.savefig(path/"fidelity.png", dpi=130)
    plt.close(fig)

    ids = sorted(k for k in packets if k.startswith("acquisition-") and k.endswith("-projection")
                 and "-affine-" not in k)
    candidates = [ids[i] for i in np.unique([0, len(ids)//3, 2*len(ids)//3, len(ids)-1])]
    fig = plt.figure(figsize=(2.8*len(candidates), 4.8), layout="constrained", facecolor="#0b171d")
    for i, key in enumerate(candidates):
        packet = packets[key]
        box = np.asarray(packet["meta"]["viewBounds"])
        v = np.asarray(packet["vertices"]).reshape(*packet["shape"], 3)
        v[~np.asarray(packet["surfaceMask"])] = np.nan
        for j in range(2):
            a = fig.add_subplot(2, len(candidates), 1+i+j*len(candidates), projection="3d",
                                facecolor="#0b171d")
            a.plot_surface(*np.moveaxis(v, -1, 0), rstride=3, cstride=3, color="#51aaa9",
                           edgecolor="#165064", linewidth=.17, alpha=.7)
            if j:
                for entry in packet["tracks"]:
                    if entry["role"] != "replica":
                        a.plot(*np.asarray(entry["points"]).T, color=entry["color"], linewidth=.8)
            a.set(xlim=box[:, 0], ylim=box[:, 1], zlim=box[:, 2])
            a.set_box_aspect(np.maximum(np.ptp(box, axis=0), 1e-6))
            a.view_init(elev=34, azim=-56)
            a.set_axis_off()
            if not j:
                a.set_title(packet["subtitle"].split(" / ")[-1], color="#f9e7ce", fontsize=10)
    fig.savefig(path/"contact.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def _assemble(path, s, refs, sweeps, surfaces):
    packets, rows, all_errors = {}, [], {}
    series = {"schema": 1, "default": "acquisition-00-projection", "periods": {}}
    for period in PERIODS:
        ref = refs.get(period, refs.get("acquisition"))
        if ref:
            doc = read(ref/"reference.json")
            with np.load(ref/"selected.npz", allow_pickle=False) as f:
                white = f["predictions"]
            label = doc["label"] if period in refs else "Estimated mean-dynamics reference"
        else:
            doc, white, label = None, None, "Reference unavailable"
        fit = s.fits[period]
        baseline = read(fit/"blocked.json")["summary"]
        blocked = read(sweeps[period]/"blocked.json")["summary"]
        choices = read(sweeps[period]/"sweep.json")["levels"]
        items = series["periods"][period] = {"stops": []}
        for i, level in enumerate([*choices, {"key": "affine", "label": "Affine", "edf": 3.}]):
            key = level["key"]
            stop = f"{i:02d}" if key != "affine" else key
            name = level["label"]
            item = {"id": stop, "label": name, "metric": None}
            if key != "affine":
                items["stops"].append(item)
            else:
                items["affine"] = item
            patch, display, metric_ok, metrics = surfaces[period, key]
            original_degree = "affine" if key == "affine" else "quadratic"
            measurement = (baseline if key == "affine" else blocked)[key]
            for method in METHODS:
                if method == "metric" and not metric_ok:
                    continue
                old = f"terrain-{period}-{original_degree}-{method}"
                original = read(s.terrain.verified("scenes", old)/"scene.json")
                scene_id = f"{period}-{stop}-{method}"
                item[method] = scene_id
                packet, stats, error = new_scene(original, s.c.run_id, period, stop, name,
                    method, patch/"patch.npz", display/f"{key}.npz", fit/"predictions.npz",
                    measurement, white, label, doc, metric_ok,
                    {u.name: file_hash(u/"manifest.json") for u in (fit, patch, display, *((ref,) if ref else ()))})
                packet["duration"] = s.c.settings["duration"]
                if s.args.smoke:
                    packet.update(intro=.20, hold=.26)
                packets[scene_id] = packet
                row = {**stats, "period": period, "detail": stop, "level": key, "method": method,
                       "label": name, "edf": level["edf"], "metric_available": metric_ok,
                       "metric_notes": metrics, "diagnostic_reconstruction":
                       measurement["diagnostic"]["relative_to_training_mean"]}
                rows.append(row)
                all_errors[scene_id] = error

    (path/"scenes").mkdir(exist_ok=True)
    for period in PERIODS:
        for method in METHODS:
            sub = {k: v for k, v in packets.items() if k.startswith(period+"-") and k.endswith("-"+method)}
            pts = [np.asarray(packet["vertices"])[np.asarray(packet["surfaceMask"]).ravel()]
                   for packet in sub.values()]
            pts.extend(np.asarray(tr["points"]) for packet in sub.values() for tr in packet["tracks"])
            clipped = np.concatenate(pts)
            bounds = np.stack((clipped.min(axis=0), clipped.max(axis=0)))
            margin = max(np.ptp(bounds, axis=0).max(), 1e-4)*1e-4
            bounds = (bounds+np.array([[-margin], [margin]])).tolist()
            common = np.logical_and.reduce([np.isfinite(all_errors[k]) for k in sub])
            for k, packet in sub.items():
                packet["meta"]["viewBounds"] = bounds
                _atomic_write_json(path/"scenes"/(k+".json"), packet)
                r = next(v for v in rows if f"{v['period']}-{v['detail']}-{v['method']}" == k)
                e = all_errors[k][common]
                r["common_cells"] = {"count": len(e), "median": float(np.median(e)) if len(e) else None,
                                     "p95": float(np.quantile(e, .95)) if len(e) else None}
    default = packets[series["default"]]
    _atomic_write_json(path/"series.json", series)
    _atomic_write_json(path/"study.json", {"default_label": "Acquisition / Quadratic / Projection",
                       "default_metrics": default["fidelity"], "rows": rows,
                       "affine": "Sealed Phase 8 reference, not on the spline ladder",
                       "metric_exclusions": [{"period": p, "level": k, "reason": meta}
                                             for (p, k), (_, _, ok, meta) in surfaces.items() if not ok]})
    _figures(path, rows, packets)


def geometry(s, identity):
    from .living_surface import display_stop, fit_period

    c = s.c
    surface_code = ("living_surface.py", "fisher_geometry/terrain.py", "fisher_geometry/terrain_render.py")
    s.stage = "9C"
    stops = 3 if s.args.smoke else c.settings["stops"]
    sweeps = {period: s.do("9c-"+period, lambda p: fit_period(p, s.capture, s.foundation,
                  s.fits[period], s.original[period, "quadratic"], s.beat, stops=stops),
                  (identity, s.fits[period], s.original[period, "quadratic"]), code=surface_code)
              for period in PERIODS}
    levels = {period: [r["key"] for r in read(sweep/"sweep.json")["levels"] if r["key"] != "quadratic"]
              for period, sweep in sweeps.items()}
    s.stage = "9D"

    def patch_job(period, key, refinement=False):
        name = f"9d-{period}-{key}" + ("-fine" if refinement else "")
        patch, sweep = s.original[period, "quadratic"], sweeps[period]
        return (name, "patch", {"capture": s.capture, "foundation": s.foundation,
                 "patch": patch, "sweep": sweep, "key": key, "refinement": refinement},
                (identity, sweep, patch), {"refinement": refinement}, surface_code)

    jobs = [patch_job(period, key) for period in PERIODS for key in levels[period]]
    refinements = {(period, k): patch_job(period, k, True)
                   for period, keys in levels.items() for k in {keys[-1], keys[len(keys)//2]}}
    jobs.extend(refinements.values())
    # CPU processes also keep the torch Jacobian state and NumPy workspaces independent.
    patches = s.workers(jobs, limit=5)
    surfaces = {(period, key): (s.original[period, key], s.displays[period], True, [])
                for period in PERIODS for key in ("affine", "quadratic")}
    for period, keys in levels.items():
        baseline = s.displays[period]
        for key in keys:
            patch = patches[f"9d-{period}-{key}"]
            fine_job = refinements.get((period, key))
            fine = None if fine_job is None else patches[fine_job[0]]
            display = s.do(f"9d-display-{period}-{key}", lambda p: display_stop(
                p, baseline, patch, key, s.beat, bending_weights=(.005, .05, .5),
                refined_patch=fine, prior_metric=baseline/"quadratic.npz"),
                (baseline, patch, *((fine,) if fine else ())), code=surface_code)
            checks = read(display/f"{key}.json")
            surfaces[period, key] = patch, display, checks["metric_qualified"], checks["metric_notes"]
    return sweeps, surfaces


def finish(s, identity, refs, prepared):
    c = s.c
    sweeps, surfaces = prepared
    s.stage = "9D"
    sources = tuple(dict.fromkeys([identity, *refs.values(), *sweeps.values(),
                        *(x for group in surfaces.values() for x in group[:2])]))
    routes = s.do("9d-scenes", lambda p: _assemble(p, s, refs, sweeps, surfaces), sources,
                  code=("living_exhibit.py", "living_pipeline.py", "scenes.py"))
    if s.args.through == "scenes":
        return

    from .living_viewer import package, verify
    from .rendering.render import ASSETS
    s.stage = "9E"
    gallery = s.do("living-gallery", lambda p: package(s.base_viewer, routes, p), (routes,),
                   kind="renders", extra={"base_zip": file_hash(s.base_viewer)},
                   code=("living_viewer.py", *("rendering/"+name for name in ASSETS)))

    def inspect(p):
        bundle = gallery/"crosswind-viewer.zip"
        statuses = verify(bundle, source_gallery_zip=s.base_viewer, browser=False)
        command = [sys.executable, "-m", "mathematical_art.rendering.check_bundle",
                   os.fspath(bundle), "--originals", "--gain", "--landscape", "--terrain", "--living",
                   "--output", os.fspath(p/"stills")]
        if s.args.browser:
            command += ["--browser", s.args.browser]
        _check_process(command, p/"browser.log", lambda message, reserve: s.beat(message),
                       "Checking the isolated Living Terrain viewer")
        still = p/"stills"/"poster.png"
        if not still.exists():
            still = p/"stills"/"living-terrain-1280-paths.png"
        _atomic_write_bytes(p/"poster.png", still.read_bytes())
        _atomic_write_json(p/"verification.json", {**statuses, "offline_browser": True})

    s.do("living-check", inspect, (gallery,), kind="renders",
         code=("rendering/check_bundle.py", "living_viewer.py", "living_pipeline.py"))
    c.write_status(state="complete", detail="Living Terrain gallery and offline checks sealed")
    s.report()
    _atomic_write_json(c.root/"COMPLETED", {"schema": 1, "finished": stamp(),
                       "active_seconds": c.wall(), "gallery": file_hash(gallery/"manifest.json")})
