"""Measured frozen visual inference and actual FD+TD head work."""

from dataclasses import replace
import time

import numpy as np
import torch

from numerical_experiment.picar.fix2_data import history_batch, TASK, observation_row
from numerical_experiment.picar_head_awac.model import Heads
from numerical_experiment.picar_head_awac.learner import Learner
from numerical_experiment.picar_head_rank.numerics import _initial_factor
from numerical_experiment.picar_timely_coaching.teacher import SchemaTeacher
from numerical_experiment.picar_timely_coaching.trajectory import PROMPT
from src.robotics.simulator import PyBulletBackend
from .config import seed


def set_pixels(encoder, pixels):
    processor = encoder.base.processor.image_processor
    processor.size = {**processor.size, "longest_edge": pixels, "shortest_edge": 56*56}
    # Older Transformers processors expose both attributes and size.
    if hasattr(processor, "max_pixels"):
        processor.max_pixels = pixels
    encoder.base.provenance["processor_pixels"] = [56*56, pixels]
    encoder.provenance["processor_pixels"] = [56*56, pixels]
    encoder.clear_caches()
    encoder.base.clear_caches()


def profile(encoder, recipe, store, check):
    from .geometry import simulator
    state = store.load_checkpoint(trusted=True) or {"rows": [], "head_profiles": []}
    for width, height in ((160, 120), (224, 168), (320, 240), (448, 336))[len(state["rows"]):]:
        set_pixels(encoder, width*height)
        seconds, diagnostic = [], None
        with PyBulletBackend(replace(simulator(fixed="initial_A", width=width, height=height), realtime=False)) as sim:
            observation = sim.reset(seed=seed("resource_layout"))
            history = history_batch([observation_row(observation)], contexts=[{"text": TASK, "issued_at": 0.}],
                deadline=20., width=width, height=height)
        torch.cuda.reset_peak_memory_stats()
        for repetition in range(4):
            encoder.clear_caches()
            tick = time.monotonic()
            with torch.no_grad():
                encoder.inference_features(history, role="learner")
            torch.cuda.synchronize()
            seconds.append(time.monotonic()-tick)
        teacher = SchemaTeacher(encoder.teacher_encoder, PROMPT)
        teacher.max_pixels = width*height
        tick = time.monotonic()
        target = teacher.distribution(history, probability_floor=.001)
        teacher_seconds = time.monotonic()-tick
        row = {"width": width, "height": height, "resolution": f"{width}x{height}",
               "feature_median_s": float(np.median(seconds[1:])),
               "feature_p95_s": float(np.quantile(seconds[1:], .95)),
               "teacher_seconds": teacher_seconds, "merged_tokens": encoder.latest_grid["merged_tokens"],
               "grid": encoder.latest_grid, "peak_vram_gb": torch.cuda.max_memory_allocated()/1024**3,
               "teacher_diagnostic": teacher.last_diagnostic,
               "latency_scope": "single current image; live camera-to-execution reported by subsequent teacher diagnostic"}
        free, total = torch.cuda.mem_get_info()
        row.update(device_used_gb=(total-free)/1024**3,
                   peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3)
        state["rows"].append(row)
        store.checkpoint(state, progress={"stage": "resolution timing", "rows": state["rows"]})
        check()
    for hidden in (64, 128)[len(state["head_profiles"]):]:
        from .model import SpatialStudent
        model = SpatialStudent(encoder, hidden)
        for name, p in model.named_parameters():
            if name.startswith(("fusion.", "projection.", "recurrent.", "action_head.")) and ".ltm." in name:
                p.requires_grad_(True)
        synthetic = torch.randn(64, 4, encoder.hidden_size)
        inputs = {"executed_actions": torch.zeros(64, 4, 4), "elapsed": torch.ones(64, 4, 1)}
        timings = []
        for _ in range(4):
            tick = time.monotonic()
            model.zero_grad(set_to_none=True)
            model._run(inputs, synthetic)[0]["action_mean"].square().mean().backward()
            timings.append(time.monotonic()-tick)
        offline_seconds = float(np.median(timings[1:]))
        model.requires_grad_(False)
        learner = Learner(Heads(hidden=hidden, seed=seed("heads")), recipe, seed("resource_learner"), "td_fd")
        generator = torch.Generator().manual_seed(seed("resource_records"))
        records = [{"id": f"resource:{i}", "feature": torch.randn(hidden, generator=generator),
            "next_feature": torch.randn(hidden, generator=generator), "action": torch.randn(7, generator=generator),
            "return": torch.tensor(.1), "reward": torch.tensor(.01), "discount": torch.tensor(.98),
            "arrival": i, "visits": 0} for i in range(65)]
        tick = time.monotonic()
        factor = _initial_factor(learner, records[0])
        learner.archive.update(factor, alpha=0., beta=1.)
        fisher_seconds = time.monotonic()-tick
        tick = time.monotonic()
        learner.fit(records, 100)
        update_seconds = time.monotonic()-tick
        state["head_profiles"].append({"hidden_size": hidden, "update_seconds": update_seconds,
            "fisher_seconds": fisher_seconds, "offline_fit_batch_seconds": offline_seconds,
            "offline_batch_size": 64, "offline_context_length": 4,
            "batch_size": 65, "ltm": len(learner.ltm), "stm": len(learner.stm)})
        store.checkpoint(state)
        check()
    # Prefer the planned size; use richer pixels only when their measured
    # inference burden stays close. Do not silently return to the old size.
    medium = next(r for r in state["rows"] if r["width"] == 320)
    large = next(r for r in state["rows"] if r["width"] == 448)
    chosen = large if (large["feature_median_s"] <= 1.15*medium["feature_median_s"] and large["peak_vram_gb"] < 10.) else medium
    if chosen["peak_vram_gb"] > 10.5 or chosen["feature_median_s"] > .9:
        chosen = next(r for r in state["rows"] if r["width"] == 224)
    state["selected_resolution"] = [chosen["width"], chosen["height"]]
    state["selection_reason"] = "Measured feature latency and VRAM, retaining spatial features and a larger image than Fix8"
    set_pixels(encoder, chosen["width"]*chosen["height"])
    store.checkpoint(state)
    return {**state, "remaining_forecast_hours": [9., 13.], "synthetic_head_profile": True}
