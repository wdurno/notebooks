"""Four direct visual frames conditioned on one fresh canonical context row."""

from collections import Counter
import hashlib
import json
import time

import torch

from numerical_experiment.picar.models import validate_batch, _role_scope
from numerical_experiment.picar_action_delivery.encoder import encode_visual_inputs
from numerical_experiment.picar_alignment_coverage.model import (
    CoverageEncoder, canonical_inputs, input_hash, prefix,
)


class CurrentContextEncoder(CoverageEncoder):
    """Frozen, serial full-prefill inference; no language KV or batch changes.

    The spatial-token LSTM still reconstructs its bounded four-frame window.
    Only its conditioning changes: every frame receives the latest canonical
    language/action context, rather than its own historical prefix context.
    Native visual precision is retained for language placeholder substitution;
    exported features use the source frozen-row BF16 convention.
    """

    visual_capacity = 256
    context_capacity = 512
    timing_capacity = 1024

    def __init__(self, base):
        super().__init__(base)
        self.provenance["fix12_runtime"] = {
            "version": 1, "kind": "current_context_serial_shared_vision",
            "input_semantics": "all_direct_visuals_with_latest_canonical_context",
            "language": "full_prefill_no_kv_no_batching",
            "resolution": [320, 240], "context_length": 4,
        }
        self.timings, self.counters = [], Counter()
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        # This encoder is frozen even when an enclosing student is being fit.
        super().train(False)
        if isinstance(self.base.qwen, torch.nn.Module):
            self.base.qwen.eval()
        return self

    def _identity(self):
        qwen = self.base.qwen
        config = qwen.config
        config = config.to_dict() if hasattr(config, "to_dict") else vars(config)
        tensors = []
        if isinstance(qwen, torch.nn.Module):
            for name, value in (*qwen.named_parameters(), *qwen.named_buffers()):
                tensors.append((name, id(value), value._version, str(value.dtype),
                                str(value.device), tuple(value.shape)))
        # The verified model/processor provenance identifies source weights;
        # in-process identities/versions also invalidate replaced or loaded weights.
        payload = {"model": id(qwen), "processor": id(self.base.processor),
            "provenance": self.base.provenance, "config": config, "tensors": tensors,
            "selected_layers": getattr(self.base, "selected_layers", ()),
            "publication": getattr(self.base, "publication", 0), "role": "learner"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def _trim(self, cache, capacity, counter):
        while len(cache) > capacity:
            cache.popitem(last=False)
            self.counters[counter] += 1

    def _visual(self, history, identity, timing, inputs=None):
        started = time.monotonic()
        image = history["images"][0, -1]
        key = hashlib.sha256((identity + input_hash({"image": image})).encode()).hexdigest()
        if key in self.visual_rows:
            self.counters["vision_hits"] += 1
            self.visual_rows.move_to_end(key)
            timing["preprocess_seconds"] += time.monotonic()-started
            return (*self.visual_rows[key], key)
        self.counters["vision_misses"] += 1
        if inputs is None:
            inputs = canonical_inputs(self.base, history)
        grid = inputs["image_grid_thw"]
        if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
            raise ValueError("current-context vision requires one image per request")
        merge = self.base.qwen.config.vision_config.spatial_merge_size
        height, width = map(int, grid[0, 1:].tolist())
        if height <= 0 or width <= 0 or height % merge or width % merge:
            raise ValueError("visual grid is incompatible with spatial merging")
        shape = (height//merge, width//merge)
        timing["preprocess_seconds"] += time.monotonic()-started
        started = time.monotonic()
        core = self.base.qwen.model
        device = core.language_model.embed_tokens.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            graph = getattr(self, "vision_graph", None)
            if graph is None:
                result = core.get_image_features(inputs["pixel_values"].to(device),
                    grid.to(device), return_dict=True)
                visual = torch.cat(result.pooler_output, 0)
            else:
                visual = graph(inputs)
        if visual.shape != (shape[0]*shape[1], self.hidden_size):
            raise ValueError("visual token grid does not match extracted embeddings")
        # Graph replay buffers may be overwritten by the very next image.
        visual = visual.detach().clone()
        exported = visual.cpu().to(torch.bfloat16)
        self.visual_rows[key] = (visual, exported, shape)
        self._trim(self.visual_rows, self.visual_capacity, "vision_evictions")
        self.counters["vision_passes"] += 1
        timing["vision_seconds"] += time.monotonic()-started
        return visual, exported, shape, key

    def _current(self, history, identity, timing):
        started = time.monotonic()
        inputs = canonical_inputs(self.base, history)
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        if ids.ndim != 2 or ids.shape[0] != 1 or mask.shape != ids.shape or not bool(mask.any()):
            raise ValueError("current-context prefill requires one nonempty canonical request")
        key = hashlib.sha256((identity + input_hash(inputs)).encode()).hexdigest()
        timing["preprocess_seconds"] += time.monotonic()-started
        visual, exported, grid, image_key = self._visual(history, identity, timing, inputs)
        self.counters["row_hits" if key in self.rows else "row_misses"] += 1
        if key not in self.rows:
            started = time.monotonic()
            hidden = encode_visual_inputs(self.base, inputs, [visual], caller_holds_lock=True)
            last = int(mask[0].nonzero()[-1])
            context = hidden[0, last].detach().cpu().to(torch.bfloat16)
            if context.shape != (self.hidden_size,):
                raise ValueError("canonical context width does not match visual embeddings")
            self.rows[key] = (exported, context, grid, image_key)
            self._trim(self.rows, self.context_capacity, "context_evictions")
            self.counters["language_prefills"] += 1
            self.counters["backbone_requests"] += 1
            self.counters["backbone_batches"] += 1
            timing["language_seconds"] += time.monotonic()-started
        self.rows.move_to_end(key)
        return key, self.rows[key]

    @torch.no_grad()
    def row(self, history):
        """One latest-frame row, retaining the frozen-row extraction interface."""
        with self.base._lock, _role_scope("learner"):
            b, _ = validate_batch(history, self.context_length)
            if b != 1:
                raise ValueError("row requires a single history")
            key, (visual, context, grid, image_key) = self._current(
                history, self._identity(), Counter())
            self.latest_grid = {"height": grid[0], "width": grid[1], "tokens": len(visual)}
            return {"visual": visual.clone(), "context": context.clone(), "grid": list(grid),
                    "input_hash": key, "image_hash": image_key}

    @torch.no_grad()
    def forward(self, batch, *, role="learner"):
        started = time.monotonic()
        with self.base._lock:
            if role != "learner":
                return self.base(batch, role=role)
            with _role_scope("learner"):
                b, t = validate_batch(batch, self.context_length)
                identity, timing, values = self._identity(), Counter(), []
                misses = self.counters["row_misses"]
                for i in range(b):
                    history = {k: v[i:i+1] if torch.is_tensor(v) else [v[i]]
                               for k, v in batch.items()}
                    _, (latest, context, grid, _) = self._current(history, identity, timing)
                    for j in range(t):
                        if j == t-1:
                            visual, shape = latest, grid
                        else:
                            _, visual, shape, _ = self._visual(prefix(history, j), identity, timing)
                        if shape != grid:
                            raise ValueError("visual grids must agree across the history window")
                        self.latest_grid = {"height": grid[0], "width": grid[1], "tokens": len(visual)}
                        values.append(torch.cat((visual, context[None]), 0))
                result = torch.stack(values).reshape(b, t, -1, self.hidden_size)
                finished = time.monotonic()
                self.counters["forwards"] += 1
                self.counters["frames"] += b*t
                self.timings.append({"history_length": t, "batch_size": b,
                    "missing_prefixes": self.counters["row_misses"]-misses,
                    "preprocess_seconds": timing["preprocess_seconds"],
                    "vision_seconds": timing["vision_seconds"],
                    "language_seconds": timing["language_seconds"],
                    "prefill_seconds": timing["vision_seconds"]+timing["language_seconds"],
                    "total_seconds": finished-started})
                self.timings[:] = self.timings[-self.timing_capacity:]
                return result

    def runtime_metrics(self):
        with self.base._lock:
            return {"counters": dict(self.counters), "timings": [dict(t) for t in self.timings]}

    def clear_caches(self):
        with self.base._lock:
            super().clear_caches()
            self.latest_grid = None
