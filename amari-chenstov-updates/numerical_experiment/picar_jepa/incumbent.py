"""Offline frozen visual and student baselines, with no teacher or reward calls."""

import gc
import time

import numpy as np
import torch
from torch.nn import functional as F


def load(source_root, model_path=None, offline=True):
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    from numerical_experiment.picar.models import load_qwen_model
    from numerical_experiment.picar_alignment_coverage.model import CoverageStudent
    from numerical_experiment.picar_coaching.initialization import restore_representation
    from numerical_experiment.picar_creativity.reuse import load_initial
    from numerical_experiment.picar_current_context.encoder import CurrentContextEncoder
    from numerical_experiment.picar_current_context_tokens_v2 import scoped_encoder_type
    from numerical_experiment.picar_reward_repair.config import MODEL_SEED

    source = load_initial(source_root, tensors=False)
    from numerical_experiment.picar_head_rank.reuse import load_state
    selection = next((source_root / "units").glob("selection-*/COMPLETED")).parent
    parameters = load_state(selection)["parameters"]
    # Serial forward avoids graph warmup and is not on the online action clock.
    raw = load_qwen_model(**({"model_path": model_path} if model_path else {}),
        local_files_only=offline, seed=MODEL_SEED, top_layers=1, ltm_rank=4, stm_rank=1,
        hidden_size=128, context_length=4, return_bins=161, min_pixels=56*56,
        max_pixels=76800, max_tokens=2048).eval().requires_grad_(False)
    encoder = scoped_encoder_type(CurrentContextEncoder)(raw.encoder).eval()
    student = CoverageStudent(encoder)
    restore_representation(student, parameters)
    return student.eval(), source["receipts"]["selection"]["manifest_sha256"]


def history(episode, step):
    from numerical_experiment.picar.fix2_data import TASK, history_batch

    times = np.r_[0., np.cumsum(episode["dt"], dtype=np.float64)]
    rows = [{"rgb": episode["rgb"][i], "time": float(times[i]),
             "elapsed": float(episode["dt"][i - 1]) if i else 0.,
             "action": episode["action"][i - 1].tolist() if i else (0., -.13962634, 0., 0.)}
            for i in range(max(0, step - 3), step + 1)]
    return history_batch(rows, contexts=[{"text": TASK, "issued_at": 0.}], deadline=20., length=4)


@torch.inference_mode()
def extract_one(student, episode, step, *, seed, projection=None):
    h = history(episode, step)
    features, _ = student.encoder.inference_features(h, role="learner")
    _, (state, _) = student._run(h, features)
    meta = student.encoder.latest_grid
    gh, gw = meta["height"], meta["width"]
    x = features[0, -3:, :-1].float().reshape(-1, gh, gw, features.shape[-1]).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(x.cpu(), (2, 2)).flatten()
    if projection is None:
        # Fixed JL-style compression caps probe cost without fitting on test pixels.
        rng = torch.Generator().manual_seed(seed)
        projection = torch.randn((len(pooled), 512), generator=rng) / np.sqrt(512.)
    return pooled @ projection, state[0].detach().cpu().float(), projection


def extract(store, points, *, source_root, model_path, offline, seed, check):
    state = store.load_checkpoint(trusted=True) or {"D1": [], "D2": [], "seconds": 0.}
    started = time.monotonic()
    if len(state["D1"]) < len(points):
        student, identity = load(source_root, model_path, offline)
        projection = None
        state["feature_identity"] = identity
        for i in range(len(state["D1"]), len(points)):
            check()
            f, h, projection = extract_one(student, *points[i], seed=seed, projection=projection)
            state["D1"].append(f)
            state["D2"].append(h)
            if (i + 1) % 32 == 0 or i + 1 == len(points):
                state["seconds"] += time.monotonic() - started
                store.checkpoint(state, progress={"step": i + 1, "total": len(points)})
                started = time.monotonic()
        del student, projection
        gc.collect()
        torch.cuda.empty_cache()
    return {"observations": len(points), "feature_seconds": state["seconds"],
            "D1": "last three 2x2 pooled visual grids with fixed 512-d projection",
            "D2": "native last four student rows; 160x120 source upsampled to 320x240"}
