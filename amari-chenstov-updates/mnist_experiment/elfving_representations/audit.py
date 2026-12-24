"""Read-only paired geometry and refitted-head diagnostics."""

import torch

from mnist_experiment.fisher_memory_grid_registration.data import blur_pairs
from mnist_experiment.fisher_memory_grid_registration.runner import predict
from mnist_experiment.fisher_memory_regression.runtime import read_json

from .data import matched_bank
from .initialize import encode
from .numerics import diagnostics


@torch.no_grad()
def features(model, layout, theta, inputs, check):
    pieces = []
    for x in inputs.split(64):
        check()
        pieces.append(encode(model, layout, theta, x.to(theta)).cpu().double())
    return torch.cat(pieces)


@torch.no_grad()
def measure(model, layout, theta, data, diag, cfg, check):
    original = data["pretrain_x"]
    z = features(model, layout, theta, original, check)
    y = data["pretrain_y"].double()
    refits = []
    for n in sorted({min(k, len(z)) for k in (128, 512, 3000)}):
        z0, y0 = z[:n].mean(0), y[:n].mean(0)
        coef = torch.linalg.lstsq(z[:n]-z0, y[:n]-y0, rcond=1e-10, driver="gelsd").solution
        refits.append((n, z0, y0, coef))
    names = ("nominal", "blurred")
    result = {}
    for name in names:
        corners, gaps, panel = diag[name]
        # Corners are ordered ii, ij, ji, jj.
        pred = predict(model, layout, theta, corners.flatten(0, 1), 64, check).double()
        a, b, c, d = pred.reshape(-1, 4, 54).unbind(1)
        horizontal = torch.stack((a-b, c-d), dim=1).flatten(0, 1)
        vertical = torch.stack((a-c, b-d), dim=1).flatten(0, 1)
        q = features(model, layout, theta, corners.flatten(0, 1), check).reshape(-1, 4, 54)
        a, b, c, d = q.unbind(1)
        left = torch.stack((a, b), dim=1).flatten(0, 1)
        right = torch.stack((c, d), dim=1).flatten(0, 1)
        report = diagnostics(z[:256], left, right, gaps, epsilon=diag["epsilon"], target=y[:256])
        panel_z = features(model, layout, theta, panel["x"], check)
        zs = torch.linalg.svdvals(z-z.mean(0)).square()
        denom = float(zs.square().sum())
        residual = vertical-gaps
        gaps_norm = gaps.square().sum(1)
        cuts = {"small_gap_mse": gaps_norm.sqrt()/27**.5 <= 3.,
                "large_gap_mse": gaps_norm.sqrt()/27**.5 > 3.}
        row = dict(invariance_mse=float(horizontal.square().sum(-1).mean()/27),
                   gap_mse=float(residual.square().sum(-1).mean()/27),
                   gap_gain=float((vertical*gaps).sum()/gaps_norm.sum()) if gaps_norm.sum() else None,
                   gap_bias=residual.mean(0).tolist(),
                   rank=int((zs > zs[0]*1e-16).sum()),
                   effective_rank=float(zs.sum()**2/denom) if denom else 0.,
                   refit=[dict(grids=n, mse=float((((panel_z-z0)@coef+y0-panel["y"].double())
                                                   .square().sum(1)/27).mean()))
                          for n, z0, y0, coef in refits])
        for key, keep in cuts.items():
            row[key] = float(residual[keep].square().sum(1).mean()/27) if keep.any() else None
        for key, k in (("orthogonal_energy", "orthogonal_energy"), ("gap_reconstruction", "g")):
            values = report.get(k)
            row[key] = float(values.mean()) if values is not None and values.isfinite().all() else None
        result[name] = row
    return result


def audit_path(runner, store, row):
    unit = "audit-" + row["unit_id"]
    if store.is_complete(unit):
        return read_json(store.unit_path(unit)/"result.json")
    replica = row["replica"]
    cfg = runner.cfg
    with runner.treatment(row["arm"], row["strength"], row["epsilon"], row["cadence"]):
        asset, starting, data, model, layout = runner.assets("confirmation--grid", replica, "confirmation")
        if asset != row["asset_id"]:
            raise ValueError("representation audit changed initialization")
        state = store.load_checkpoint(row["unit_id"])
        store.begin(unit, {"kind": "elfving_audit", "path": row["unit_id"], "asset_id": asset})
        plan = data["plan"]
        bank = matched_bank(runner.source, plan["diagnostic_reserve_ids"],
                            plan["diagnostic_reserve_transforms"],
                            cfg.seed_for("confirmation--grid", replica, "audit_rectangles"), runner.check)
        indices = torch.arange(len(bank.rows))
        corners = bank.corners(data["diagnostic_reserve_x"], indices)
        gaps = bank.gaps(data["diagnostic_reserve_y"], indices)
        blurred = blur_pairs(corners.flatten(0, 1), .75, cfg.blur_max, runner.check).reshape_as(corners)
        diag = dict(nominal=(corners, gaps, data["panels"]["base"]),
                    blurred=(blurred, gaps, data["panels"]["novel"]), epsilon=row["epsilon"])
        result = {key: measure(model, layout, theta.to(cfg.device), data, diag, cfg, runner.check)
                  for key, theta in (("initial", starting["theta"]),
                                     ("endpoint", state["learner"]["theta"]))}
        store.write_json(unit, "result.json", result)
        store.complete(unit)
    return result
