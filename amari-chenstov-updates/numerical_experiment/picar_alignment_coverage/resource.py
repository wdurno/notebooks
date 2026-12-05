"""Device measurements and causal input checks before expensive collection."""

from dataclasses import replace
import hashlib
import time

import numpy as np
import torch

from numerical_experiment.picar.fix2_data import history_batch, TASK, observation_row
from numerical_experiment.picar_initialization_repair.execution import teacher_context
from numerical_experiment.picar.dense_roles import prepare_conversation
from numerical_experiment.picar_timely_coaching.trajectory import PROMPT
from numerical_experiment.picar_spatial_student.geometry import simulator
from numerical_experiment.picar_head_awac.model import Heads
from numerical_experiment.picar_head_rank.numerics import _initial_factor
from src.robotics.simulator import PyBulletBackend
from .model import CoverageStudent, canonical_inputs, input_hash
from .learner import Learner
from .config import seed


def profile(encoder, recipe, store, check):
    torch.cuda.reset_peak_memory_stats()
    with PyBulletBackend(replace(simulator(fixed="initial_A"), realtime=False)) as sim:
        obs = sim.reset(seed=seed("resource_layout"))
        history = history_batch([observation_row(obs)], contexts=[{"text": TASK, "issued_at": 0.},
            {"text": "For the next action, steer left while moving forward.", "issued_at": 0.}],
            deadline=20., width=320, height=240)
    expected = prepare_conversation(encoder.base, teacher_context(history), PROMPT, frames=1, max_pixels=76800)
    actual = canonical_inputs(encoder.base, history)
    if input_hash(expected) != input_hash(actual):
        raise ValueError("teacher/student canonical prefill inputs differ")
    seconds = []
    for _ in range(3):
        encoder.clear_caches()
        tick = time.monotonic()
        with torch.no_grad():
            features = encoder(history, role="learner")
        torch.cuda.synchronize()
        seconds.append(time.monotonic()-tick)
    changed = {**history, "contexts": [[history["contexts"][0][0],
        {"text": "For the next action, steer right while moving forward.", "issued_at": 0.}]]}
    with torch.no_grad():
        other = encoder(changed, role="learner")
    difference = float((features[0, 0, -1].float()-other[0, 0, -1].float()).norm())
    if difference <= 0 or not torch.equal(features[0, 0, :-1], other[0, 0, :-1]):
        raise ValueError("language must change context while direct vision stays identical")
    model = CoverageStudent(encoder).representation_to("cuda")
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("encoder."))
    model.train()
    model.encoder.eval()
    inputs = {"executed_actions": torch.zeros(64, 4, 4), "elapsed": torch.ones(64, 4, 1)}
    synthetic = features.expand(64, 4, -1, -1).contiguous()
    timings = []
    for _ in range(5):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tick = time.monotonic()
        model._run(inputs, synthetic)[0]["action_mean"].square().mean().backward()
        torch.cuda.synchronize()
        timings.append(time.monotonic()-tick)
    fitted = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("encoder."))
    model.requires_grad_(False).representation_to("cpu")
    learner = Learner(Heads(hidden=128, seed=seed("heads")), recipe, seed("resource_learner"), "td_fd")
    generator = torch.Generator().manual_seed(seed("resource_records"))
    records = [{"id": f"profile:{i}", "feature": torch.randn(128, generator=generator),
        "next_feature": torch.randn(128, generator=generator), "action": torch.randn(7, generator=generator),
        "return": torch.tensor(.1), "reward": torch.tensor(.01), "discount": torch.tensor(.98),
        "arrival": i, "visits": 0} for i in range(65)]
    for i in range(32):
        factor = _initial_factor(learner, records[i])
        learner.archive.update(factor, alpha=i/(i+1), beta=1/(i+1))
    tick = time.monotonic()
    learner.fit(records, 100)
    update_seconds = time.monotonic()-tick
    free, total = torch.cuda.mem_get_info()
    result = {"prompt_input_parity": True, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "canonical_input_hash": input_hash(actual), "context_response_norm": difference,
        "direct_vision_instruction_invariant": True, "feature_median_s": float(np.median(seconds[1:])),
        "offline_fit_batch_seconds": float(np.median(timings[1:])), "offline_batch_size": 64,
        "context_length": 4, "grid": encoder.latest_grid, "hidden_size": 128,
        "fitted_parameters": fitted, "online_ltm": len(learner.ltm), "online_stm": len(learner.stm),
        "ewc_rank": recipe.rank, "update_seconds": update_seconds,
        "device_used_gb": (total-free)/1024**3, "peak_vram_gb": torch.cuda.max_memory_allocated()/1024**3,
        "remaining_forecast_hours": [8., 14.], "diagnostic_only": True}
    store.checkpoint({"stage": "done"}, progress=result)
    check()
    return result
