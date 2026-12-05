"""Six ordered image regions plus causal text; no transformer optimization."""

import copy
import hashlib
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from numerical_experiment.picar.models import (
    ContextEncoder, PiCarStudent, STMLinear, render_context, validate_batch,
)
from .config import seed


def spatial_summaries(tokens, grid, merge=2):
    """Qwen's post-merger image sequence is time, row, column ordered."""
    time, height, width = map(int, grid)
    if time != 1 or height % merge or width % merge:
        raise ValueError("expected one static image with an integral merged grid")
    height, width = height // merge, width // merge
    if height < 2 or width < 3 or len(tokens) != height * width:
        raise ValueError("image-token count/grid cannot support a 2x3 spatial summary")
    image = tokens.reshape(height, width, -1)
    return torch.stack([image[r*height//2:(r+1)*height//2, c*width//3:(c+1)*width//3].mean((0, 1))
                        for r in range(2) for c in range(3)])


class SpatialEncoder(ContextEncoder):
    """Delegate role inference; cache only fully frozen learner row outputs."""

    def __init__(self, base, capacity=512):
        super().__init__(context_length=base.context_length, max_context_chars=base.max_context_chars)
        self.base = base
        self.hidden_size = base.hidden_size * 7
        self.capacity = capacity
        self.rows = OrderedDict()
        self._lock = base._lock
        self.provenance = {**copy.deepcopy(base.provenance), "spatial_features": {
            "version": 1, "grid": [2, 3], "contextual_vectors": 1,
            "order": "row_major_then_context", "frozen": True}}
        self.latest_grid = None

    @property
    def teacher_encoder(self):
        return self.base

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("base"), name)

    @torch.no_grad()
    def forward(self, batch, *, role="learner"):
        if role != "learner":
            return self.base(batch, role=role)
        b, t = validate_batch(batch, self.context_length)
        values = []
        for i in range(b):
            for j in range(t):
                text = render_context(batch, i, j, max_chars=self.max_context_chars)
                rgb = batch["images"][i, j].detach().cpu().contiguous()
                key = hashlib.sha256(text.encode() + str(rgb.dtype).encode() +
                    str(tuple(rgb.shape)).encode() + rgb.numpy().tobytes()).hexdigest()
                if key not in self.rows:
                    conversation = [{"role": "user", "content": [
                        {"type": "image"}, {"type": "text", "text": text}]}]
                    message = self.base.processor.apply_chat_template(conversation, tokenize=False,
                        add_generation_prompt=True)
                    inputs = dict(self.base.processor(text=[message], images=[rgb], padding=True,
                        return_tensors="pt", do_rescale=False, min_pixels=56*56,
                        max_pixels=self.provenance["processor_pixels"][1]))
                    hidden = self.base.encode_processed(inputs, role="learner")
                    mask = inputs["input_ids"][0] == self.base.qwen.config.image_token_id
                    grid = inputs["image_grid_thw"][0]
                    merge = self.base.qwen.config.vision_config.spatial_merge_size
                    regions = spatial_summaries(hidden[0, mask.to(hidden.device)], grid, merge)
                    last = int(inputs["attention_mask"][0].nonzero()[-1])
                    vector = torch.cat((regions, hidden[0, last:last+1]), 0).flatten()
                    self.rows[key] = vector.detach().cpu()
                    self.latest_grid = {"patch_grid": grid.tolist(), "merged_tokens": int(mask.sum()),
                                        "summaries": 7, "processed_height": int(grid[1])*14,
                                        "processed_width": int(grid[2])*14}
                    if len(self.rows) > self.capacity:
                        self.rows.popitem(last=False)
                self.rows.move_to_end(key)
                values.append(self.rows[key])
        return torch.stack(values).reshape(b, t, -1)

    def clear_caches(self):
        super().clear_caches()
        if hasattr(self, "rows"):
            self.rows.clear()


class SpatialStudent(PiCarStudent):
    def __init__(self, encoder, hidden_size=64):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed(f"student:{hidden_size}"))
            super().__init__(encoder, hidden_size=hidden_size, return_bins=161, stm_rank=1,
                             factor_seed=seed(f"factors:{hidden_size}"))
            self.fusion = STMLinear(encoder.hidden_size // 7, 64, stm_rank=1,
                generator=torch.Generator().manual_seed(seed(f"fusion:{hidden_size}")))
            self.projection = STMLinear(7*64+5, hidden_size, stm_rank=1,
                generator=torch.Generator().manual_seed(seed(f"projection:{hidden_size}")))
        self.provenance = {"version": 1, "summaries": 7, "shared_width": 64,
                           "hidden_size": hidden_size, "context_length": 4}
        self.requires_grad_(False).eval()

    def _run(self, batch, features, state=None):
        b, t = features.shape[:2]
        features = features.to(self.fusion.ltm.weight)
        channels = features.reshape(b, t, 7, -1)
        fused = self.fusion(F.rms_norm(channels, (channels.shape[-1],), eps=1e-6)).tanh().flatten(-2)
        controls = torch.cat((batch["executed_actions"], batch["elapsed"]), -1).to(fused)
        x = self.projection(torch.cat((fused, controls), -1)).tanh()
        h, c = (x.new_zeros(b, self.hidden_size), x.new_zeros(b, self.hidden_size)) if state is None else (state.h, state.c)
        for j in range(0 if state is None else t-1, t):
            h, c = self.recurrent(x[:, j], (h, c))
        return {"return_logits": self.return_head(h), "action_mean": self.action_head(h)}, (h, c)


class FixedSizeScorer:
    """Keep the evaluator's previous 160x120 target preprocessing explicit."""

    def __init__(self, scorer):
        self.scorer = scorer

    def __getattr__(self, name):
        return getattr(self.scorer, name)

    def score_rgb(self, rgb):
        import numpy as np
        from PIL import Image
        resized = np.asarray(Image.fromarray(rgb).resize((160, 120), Image.Resampling.BILINEAR))
        return self.scorer.score_rgb(resized)

    def score(self, history, pan_rad):
        rgb = history["images"][0, -1].detach().cpu()
        if rgb.dtype != torch.uint8:
            rgb = (rgb * 255).round().clamp(0, 255).to(torch.uint8)
        return self.score_rgb(rgb.permute(1, 2, 0).numpy())
