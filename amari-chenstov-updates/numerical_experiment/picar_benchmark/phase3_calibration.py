"""Disjoint exploration and clean settings-calibration inputs for Phase 3A."""

import numpy as np
import torch

from . import campaign, phase3_protocol as protocol, storage, teacher, timing_campaign
from .phase3_corrections import SettingsConfig
from .phase3_sim import rollout
from .phase3_types import pack, unpack


SETTINGS_LAYOUTS = 16
SETTINGS_BANK = "p3-clean-settings-v2"


def exploration_inputs(source):
    bank = storage.sealed(source, "bank-p3-owner-independent-prior", verify=True)
    if bank is None or len(bank["accepted"]) != 64:
        raise RuntimeError("The sealed exploratory layout bank is incomplete")
    data, sources = [], {}
    timed_out = 0
    for i, scene in enumerate(bank["accepted"]):
        for j, choice in enumerate(teacher.CONVENTIONS[scene["task"]]):
            key = f"p3-prior-{i:03d}-{j}"
            receipt = storage.sealed(source, key, verify=True)
            if receipt is None or receipt["seed"] != scene["seed"] or receipt["choice"] != choice:
                raise RuntimeError(f"Exploratory prior receipt does not match {key}")
            unit = source / "units" / key
            data.extend(unpack(r) for r in torch.load(unit / "transitions.pt", weights_only=True))
            sources[key] = storage.digest(unit / "COMPLETED")
            timed_out += int(receipt["reason"] == "deadline")
    if len(data) < 128:
        raise RuntimeError("Missing exploratory physical-action transitions")
    return data, {row["seed"] for row in bank["accepted"]}, dict(
        episodes=len(sources), timeouts=timed_out, transitions=len(data), receipts=sources)


def settings_bands(episodes):
    spans = {"near": [], "far": []}
    successes = dict.fromkeys(spans, 0)
    for choice, success, rows in episodes:
        if not success:
            continue
        successes[choice] += 1
        for row in rows:
            if row.action.abs().max() <= .025 and row.obs.red_span > 0:
                spans[choice].append(row.obs.red_span)
    available = {key: len(items) for key, items in spans.items()}
    if min(available.values()) < 5:
        raise campaign.Held(f"Clean settings calibration lacks stationary visible labels: {available}")
    medians = {key: float(np.median(items)) for key, items in spans.items()}
    if medians["far"] >= medians["near"]:
        raise campaign.Held(f"Clean settings calibration did not separate the camera widths: {medians}")
    mid = (medians["far"] + medians["near"]) / 2
    far_lo = max(.005, float(np.quantile(spans["far"], .05)) - .018)
    near_hi = min(1., float(np.quantile(spans["near"], .95)) + .018)
    if not far_lo < mid - .002 < mid + .002 < near_hi:
        raise campaign.Held("Clean setting spans do not support the fixed ambiguous interval")
    config = SettingsConfig(far_span=(far_lo, mid - .002), near_span=(mid + .002, near_hi))
    return config, dict(successes=successes, stationary_rows=available, median_width=medians)


def clean_settings(c, model, exploration_seeds):
    bank = timing_campaign.bank(c, SETTINGS_BANK, SETTINGS_LAYOUTS)
    if exploration_seeds & {s.seed for s in bank}:
        raise RuntimeError("Clean settings and exploratory prior layouts overlap")
    scenes = [scene for scene in bank if scene.task == "stop"]
    episodes = []
    c.operation_is("3A", "Collect noise-free stops for simple settings", len(scenes) * 2, rate_unit="episodes")
    for i, scene in enumerate(scenes):
        for j, choice in enumerate(teacher.CONVENTIONS["stop"]):
            c.guard()
            key = f"p3-settings-clean-{i:03d}-{j}"
            directory = c.root / "units" / key
            meta = storage.sealed(c.root, key, verify=True)
            if meta is None:
                result, rows = rollout(model, c.device, scene, choice, protocol.Fixed(j), c.seed(key),
                                       phase="settings-calibration", train=False, retain=True)
                if not protocol.verify_trace(result):
                    raise RuntimeError("Invalid execution in a clean settings demonstration")
                meta = dict(seed=scene.seed, choice=choice, **result)
                with storage.unit(c.root, key) as pending:
                    torch.save([pack(row) for row in rows], pending / "transitions.pt")
                    storage.write(pending / "summary.json", meta)
                c.fresh_work += 1
            if meta["seed"] != scene.seed or meta["choice"] != choice:
                raise RuntimeError("Clean setting episode identity changed")
            rows = [unpack(r) for r in torch.load(directory / "transitions.pt", weights_only=True)]
            episodes.append((choice, meta["success"], rows))
            c.done = len(episodes)
    config, evidence = settings_bands(episodes)
    print(f"Clean settings calibration: {evidence}", flush=True)
    return config, {**evidence, "episodes": len(episodes), "layouts": len(scenes), "used_for_replay": False}
