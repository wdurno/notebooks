"""Frozen vision tokens and teacher-prompt conditioning for a compact LSTM."""

from collections import OrderedDict
import copy
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

from numerical_experiment.picar.models import ContextEncoder, validate_batch
from numerical_experiment.picar.dense_roles import prepare_conversation
from numerical_experiment.picar_initialization_repair.execution import teacher_context
from numerical_experiment.picar_timely_coaching.trajectory import PROMPT
from .config import seed


def prefix(history, step):
    temporal = {"images", "executed_actions", "elapsed", "decision_time"}
    return {k: v[:, :step+1] if k in temporal else v for k, v in history.items()}


def canonical_inputs(base, history):
    return prepare_conversation(base, teacher_context(history), PROMPT,
                                frames=1, max_pixels=320*240)


def input_hash(inputs):
    digest = hashlib.sha256()
    for key in sorted(inputs):
        value = inputs[key].detach().cpu().contiguous()
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class CoverageEncoder(ContextEncoder):
    """Cache frozen rows only; language prefill never sees the teacher answer."""

    def __init__(self, base):
        super().__init__(context_length=4, max_context_chars=base.max_context_chars)
        self.base, self.hidden_size = base, base.hidden_size
        self._lock = base._lock
        self.provenance = {**copy.deepcopy(base.provenance), "fix10_features": {
            "version": 1, "vision_source": "get_image_features.pooler_output",
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
            "context_source": "last_prefill_hidden_state", "max_pixels": 76800}}
        self.rows, self.visual_rows = OrderedDict(), OrderedDict()
        self.latest_grid = None

    @property
    def teacher_encoder(self):
        return self.base

    @torch.no_grad()
    def row(self, history):
        inputs = canonical_inputs(self.base, history)
        key = input_hash(inputs)
        if key not in self.rows:
            image = history["images"][0, -1].detach().cpu().contiguous()
            image_key = hashlib.sha256(image.numpy().tobytes()).hexdigest()
            with self.base._lock:
                core = self.base.qwen.model
                device = core.language_model.embed_tokens.weight.device
                if image_key not in self.visual_rows:
                    result = core.get_image_features(inputs["pixel_values"].to(device),
                        inputs["image_grid_thw"].to(device), return_dict=True)
                    visual = torch.cat(result.pooler_output, 0).detach().cpu().to(torch.bfloat16)
                    self.visual_rows[image_key] = visual
                    if len(self.visual_rows) > 256:
                        self.visual_rows.popitem(last=False)
                else:
                    visual = self.visual_rows[image_key]
                hidden = self.base.encode_processed(inputs, role="learner")
                last = int(inputs["attention_mask"][0].nonzero()[-1])
                context = hidden[0, last].detach().cpu().to(torch.bfloat16)
            grid = inputs["image_grid_thw"][0].tolist()
            merge = self.base.qwen.config.vision_config.spatial_merge_size
            grid = [int(grid[1])//merge, int(grid[2])//merge]
            if len(visual) != grid[0]*grid[1]:
                raise ValueError("visual token grid does not match extracted embeddings")
            self.rows[key] = (visual, context, grid, image_key)
            if len(self.rows) > 512:
                self.rows.popitem(last=False)
        self.rows.move_to_end(key)
        visual, context, grid, image_key = self.rows[key]
        self.latest_grid = {"height": grid[0], "width": grid[1], "tokens": len(visual)}
        return {"visual": visual, "context": context, "grid": grid,
                "input_hash": key, "image_hash": image_key}

    @torch.no_grad()
    def forward(self, batch, *, role="learner"):
        if role != "learner":
            return self.base(batch, role=role)
        b, t = validate_batch(batch, self.context_length)
        rows = []
        for i in range(b):
            history = {k: v[i:i+1] if torch.is_tensor(v) else [v[i]]
                       for k, v in batch.items()}
            for j in range(t):
                row = self.row(prefix(history, j))
                rows.append(torch.cat((row["visual"], row["context"][None]), 0))
        return torch.stack(rows).reshape(b, t, -1, self.hidden_size)

    def clear_caches(self):
        super().clear_caches()
        if hasattr(self, "rows"):
            self.rows.clear()
            self.visual_rows.clear()


class CoverageStudent(nn.Module):
    """Offline-fitted token-stream S128; online changes belong to separate heads."""

    def __init__(self, encoder, hidden_size=128):
        super().__init__()
        if hidden_size != 128:
            raise ValueError("Fix10 has one fixed S128 architecture")
        self.encoder, self.hidden_size = encoder, hidden_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed("student"))
            self.visual_projection = nn.Linear(encoder.hidden_size, 64)
            self.guidance_projection = nn.Linear(encoder.hidden_size, 64)
            self.recurrent = nn.LSTM(64+64+5+3, hidden_size, batch_first=True)
            self.action_head = nn.Linear(hidden_size, 7)
        self.provenance = {"hidden_size": 128, "visual_width": 64, "guidance_width": 64,
                           "context_length": 4, "memory": "reconstructed_four_frame_window"}
        self.requires_grad_(False).eval()

    def _run(self, batch, features, state=None):
        if state is not None:
            raise ValueError("Fix10 reconstructs its four-frame window from zero")
        reference = self.visual_projection.weight
        values = features.to(reference)
        b, t, slots, width = values.shape
        n = slots-1
        grid = batch.get("visual_grid")
        if grid is None:
            # Fixed 320x240 processor yields 8x11 merged tokens; tiny tests pass a grid.
            grid = (8, 11)
        gh, gw = map(int, grid)
        if gh*gw != n:
            raise ValueError("spatial metadata does not match visual token sequence")
        vision = torch.tanh(self.visual_projection(F.rms_norm(values[:, :, :n], (width,), eps=1e-6)))
        readout = vision.new_zeros(b, t, 1, 64)
        vision = torch.cat((vision, readout), 2)
        guidance = torch.tanh(self.guidance_projection(F.rms_norm(values[:, :, -1], (width,), eps=1e-6)))
        guidance = guidance[:, :, None].expand(-1, -1, slots, -1)
        controls = torch.cat((batch["executed_actions"], batch["elapsed"]), -1).to(vision)
        controls = controls[:, :, None].expand(-1, -1, slots, -1)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, gh, device=vision.device),
                               torch.linspace(-1, 1, gw, device=vision.device), indexing="ij")
        position = torch.stack((yy.flatten(), xx.flatten(), torch.zeros(n, device=vision.device)), -1)
        position = torch.cat((position, position.new_tensor([[0., 0., 1.]])), 0)
        position = position[None, None].expand(b, t, -1, -1)
        stream = torch.cat((vision, guidance, controls, position), -1).reshape(b, t*slots, -1)
        output, (hidden, cell) = self.recurrent(stream)
        h, c = hidden[-1], cell[-1]
        return {"action_mean": self.action_head(h)}, (h, c)

    def eval(self):
        super().eval()
        return self

    def representation_to(self, device):
        for name, child in self.named_children():
            if name != "encoder":
                child.to(device)
        return self
