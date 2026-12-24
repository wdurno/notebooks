"""Share frozen vision work while retaining canonical language-prefix arithmetic."""

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import time

import torch
from torch.nn import functional as F

from numerical_experiment.picar.models import validate_batch, _role_scope
from numerical_experiment.picar_alignment_coverage.model import (
    CoverageEncoder, canonical_inputs, input_hash, prefix,
)


def collate_inputs(rows, pad_token_id):
    """Left-pad independent one-image requests; keep every original token."""
    if not rows:
        raise ValueError("cannot batch empty requests")
    keys = set(rows[0])
    if keys != {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}:
        raise ValueError(f"unsupported processed keys: {keys}")
    if any(set(r) != keys or r["input_ids"].shape[0] != 1 for r in rows):
        raise ValueError("requests must be independent single-item processed inputs")
    length = max(r["input_ids"].shape[1] for r in rows)
    result = {}
    for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0)):
        result[key] = torch.cat([F.pad(r[key], (length-r[key].shape[1], 0), value=pad)
                                 for r in rows], 0)
    for key in ("pixel_values", "image_grid_thw"):
        result[key] = torch.cat([r[key] for r in rows], 0)
    return result


def encode_visual_inputs(base, inputs, visual, *, caller_holds_lock=False):
    """Same Qwen prefix/suffix arithmetic, using already evaluated vision tokens."""
    core, text = base.qwen.model, base.qwen.model.language_model
    device = text.embed_tokens.weight.device
    with (nullcontext() if caller_holds_lock else base._lock), _role_scope("learner"), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        inputs = {k: v.to(device) for k, v in inputs.items()}
        ids, attention = inputs["input_ids"], inputs["attention_mask"]
        cache_position = torch.arange(ids.shape[1], device=device)
        kwargs = dict(position_ids=None, past_key_values=None, use_cache=False,
                      cache_position=cache_position, output_attentions=False)
        x = core.get_input_embeddings()(ids)
        image = torch.cat(visual, 0).to(x.device, x.dtype)
        mask, _ = core.get_placeholder_mask(ids, x, image_features=image)
        x = x.masked_scatter(mask, image)
        positions, _ = core.get_rope_index(ids, image_grid_thw=inputs["image_grid_thw"],
                                         attention_mask=attention)
        masks = base._qwen_masks(text, x, attention, cache_position)
        kwargs["position_embeddings"] = text.rotary_emb(x, positions)
        for layer in text.layers[:base.selected_layers[0]]:
            x = layer(x, attention_mask=masks[layer.attention_type], **kwargs)[0]
        x = x.detach().float()
        kwargs["position_embeddings"] = text.rotary_emb(x, positions)
        masks = base._qwen_masks(text, x, attention, cache_position)
        for layer in text.layers[base.selected_layers[0]:]:
            x = layer(x, attention_mask=masks[layer.attention_type], **kwargs)[0]
        return text.norm(x)


def encode_cached_inputs(base, inputs, visual, previous=None):
    """Recompute every changed suffix; retain only identical causal KV prefixes."""
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    core, text = base.qwen.model, base.qwen.model.language_model
    device = text.embed_tokens.weight.device
    with base._lock, _role_scope("learner"), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        ids = inputs["input_ids"].to(device)
        attention = inputs["attention_mask"].to(device)
        grid = inputs["image_grid_thw"].to(device)
        positions, _ = core.get_rope_index(ids, image_grid_thw=grid, attention_mask=attention)
        cpu_positions = positions.detach().cpu()
        common = 0
        if previous is not None:
            maximum = min(ids.shape[1]-1, previous["ids"].shape[1])
            equal = (inputs["input_ids"][:, :maximum] == previous["ids"][:, :maximum]).all(0)
            equal &= (inputs["attention_mask"][:, :maximum] == previous["mask"][:, :maximum]).all(0)
            equal &= (cpu_positions[..., :maximum] == previous["positions"][..., :maximum]).all((0, 1))
            mismatch = (~equal).nonzero()
            common = int(mismatch[0]) if len(mismatch) else maximum
        if common:
            cache = previous["cache"]
            cache.crop(common)
        else:
            cache = DynamicCache(config=text.config)
        x = core.get_input_embeddings()(ids)
        image = torch.cat(visual, 0).to(x.device, x.dtype)
        mask, _ = core.get_placeholder_mask(ids, x, image_features=image)
        x = x.masked_scatter(mask, image)[:, common:]
        positions = positions[..., common:]
        cache_position = torch.arange(common, ids.shape[1], device=device)

        def masks_for(value):
            kwargs = dict(config=text.config, inputs_embeds=value, attention_mask=attention,
                          cache_position=cache_position, past_key_values=cache, position_ids=None)
            masks = {"full_attention": create_causal_mask(**kwargs)}
            if text.has_sliding_layers:
                masks["sliding_attention"] = create_sliding_window_causal_mask(**kwargs)
            return masks

        # Both masks must be constructed before layer zero extends its cache.
        masks, suffix_masks = masks_for(x), masks_for(x.float())
        kwargs = dict(position_ids=None, past_key_values=cache, use_cache=True,
                      cache_position=cache_position, output_attentions=False,
                      position_embeddings=text.rotary_emb(x, positions))
        for layer in text.layers[:base.selected_layers[0]]:
            x = layer(x, attention_mask=masks[layer.attention_type], **kwargs)[0]
        x = x.detach().float()
        kwargs["position_embeddings"] = text.rotary_emb(x, positions)
        for layer in text.layers[base.selected_layers[0]:]:
            x = layer(x, attention_mask=suffix_masks[layer.attention_type], **kwargs)[0]
        return text.norm(x), {"ids": inputs["input_ids"].clone(), "mask": inputs["attention_mask"].clone(),
                             "positions": cpu_positions, "cache": cache}, common


class DeliveryEncoder(CoverageEncoder):
    """Exact-input language caching and shared frozen image computations.

    Prefixes remain independent likelihood inputs. They are not KV-cache
    continuations and an image never validates an old language embedding.
    Serial language arithmetic is the accepted default; batching is diagnostic.
    """

    def __init__(self, base, *, mode="serial_shared_vision"):
        super().__init__(base)
        if mode not in ("serial_shared_vision", "concurrent_shared_vision", "causal_prefix_cache", "batched"):
            raise ValueError("unsupported delivery strategy")
        self.mode = mode
        self.provenance = {**self.provenance, "fix12_runtime": {
            "version": 1, "kind": mode,
            "input_semantics": "fix10_canonical_inputs_unchanged"}}
        self.timings, self.counters = [], Counter()
        self._workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fix12-frozen-prefix")
        self.prefixes = OrderedDict()

    @torch.no_grad()
    def forward(self, batch, *, role="learner"):
        if role != "learner":
            return self.base(batch, role=role)
        started = time.monotonic()
        b, t = validate_batch(batch, self.context_length)
        requests, order = {}, []
        for i in range(b):
            history = {k: v[i:i+1] if torch.is_tensor(v) else [v[i]]
                       for k, v in batch.items()}
            for j in range(t):
                cut = prefix(history, j)
                inputs = canonical_inputs(self.base, cut)
                key = input_hash(inputs)
                order.append(key)
                self.counters["row_hits" if key in self.rows else "row_misses"] += 1
                if key not in self.rows:
                    requests[key] = (inputs, cut["images"][0, -1])
        processed_at = time.monotonic()
        if requests:
            keys = list(requests)
            inputs = collate_inputs([requests[k][0] for k in keys],
                                   self.base.processor.tokenizer.pad_token_id)
            with self.base._lock:
                core = self.base.qwen.model
                device = core.language_model.embed_tokens.weight.device
                visuals = []
                for key in keys:
                    original, image = requests[key]
                    image_key = hashlib.sha256(image.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                    if image_key not in self.visual_rows:
                        graph = getattr(self, "vision_graph", None)
                        if graph is None:
                            result = core.get_image_features(original["pixel_values"].to(device),
                                original["image_grid_thw"].to(device), return_dict=True)
                            value = torch.cat(result.pooler_output, 0)
                        else:
                            value = graph(original)
                        self.visual_rows[image_key] = value.detach()
                        self.counters["vision_passes"] += 1
                    visuals.append(self.visual_rows[image_key])
                vision_at = time.monotonic()
                if self.mode == "causal_prefix_cache":
                    contexts = []
                    for key, visual in zip(keys, visuals):
                        original, image = requests[key]
                        image_key = hashlib.sha256(image.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                        hidden, cached, reused = encode_cached_inputs(self.base, original, [visual],
                                                                     self.prefixes.get(image_key))
                        contexts.append(hidden[0, -1])
                        self.prefixes[image_key] = cached
                        self.prefixes.move_to_end(image_key)
                        self.counters["cached_prefix_tokens"] += reused
                        self.counters["new_language_tokens"] += hidden.shape[1]
                        while len(self.prefixes) > 8:
                            self.prefixes.popitem(last=False)
                    contexts = torch.stack(contexts)
                elif self.mode == "batched":
                    hidden = encode_visual_inputs(self.base, inputs, visuals)
                    mask = inputs["attention_mask"].to(hidden.device)
                    last = (torch.arange(mask.shape[1], device=hidden.device)[None]*mask).max(-1).values
                    contexts = hidden[torch.arange(len(keys), device=hidden.device), last]
                elif self.mode == "concurrent_shared_vision" and len(keys) > 1:
                    parent_stream = torch.cuda.current_stream(device)

                    def single(key, visual):
                        stream = torch.cuda.Stream(device=device)
                        stream.wait_stream(parent_stream)
                        with torch.cuda.stream(stream):
                            original = requests[key][0]
                            hidden = encode_visual_inputs(self.base, original, [visual], caller_holds_lock=True)
                            last = int(original["attention_mask"][0].nonzero()[-1])
                            # The blocking copy finishes this independent
                            # stream before any result escapes its owner.
                            return hidden[0, last].detach().cpu()

                    futures = [self._workers.submit(single, key, visual) for key, visual in zip(keys, visuals)]
                    contexts = torch.stack([f.result() for f in futures])
                else:
                    contexts = []
                    for key, visual in zip(keys, visuals):
                        original = requests[key][0]
                        graphs = getattr(self, "language_graphs", None)
                        length = original["input_ids"].shape[1]
                        if graphs is not None and length in graphs.graphs:
                            contexts.append(graphs(original, [visual]))
                        else:
                            hidden = encode_visual_inputs(self.base, original, [visual])
                            last = int(original["attention_mask"][0].nonzero()[-1])
                            contexts.append(hidden[0, last])
                    contexts = torch.stack(contexts)
                language_at = time.monotonic()
                contexts = contexts.detach().cpu().to(torch.bfloat16)
                visuals = [v.detach().cpu().to(torch.bfloat16) for v in visuals]
            if len(visuals) != len(keys):
                raise ValueError("Qwen did not return one visual token grid per request")
            merge = self.base.qwen.config.vision_config.spatial_merge_size
            for i, key in enumerate(keys):
                grid = inputs["image_grid_thw"][i].tolist()
                grid = [int(grid[1])//merge, int(grid[2])//merge]
                if len(visuals[i]) != grid[0]*grid[1]:
                    raise ValueError("visual grid mismatch")
                self.rows[key] = (visuals[i], contexts[i], grid, None)
            self.counters["backbone_batches"] += 1
            self.counters["backbone_requests"] += len(keys)
        values = []
        for key in order:
            visual, context, grid, _ = self.rows[key]
            self.rows.move_to_end(key)
            self.latest_grid = {"height": grid[0], "width": grid[1], "tokens": len(visual)}
            values.append(torch.cat((visual, context[None]), 0))
        while len(self.rows) > 512:
            self.rows.popitem(last=False)
        finished = time.monotonic()
        self.timings.append({"history_length": t, "batch_size": b,
            "missing_prefixes": len(requests), "preprocess_seconds": processed_at-started,
            "vision_seconds": vision_at-processed_at if requests else 0.,
            "language_seconds": language_at-vision_at if requests else 0.,
            "prefill_seconds": finished-processed_at, "total_seconds": finished-started})
        while len(self.visual_rows) > 256:
            self.visual_rows.popitem(last=False)
        self.timings[:] = self.timings[-1024:]
        return torch.stack(values).reshape(b, t, -1, self.hidden_size)

    def runtime_metrics(self):
        return {"counters": dict(self.counters), "timings": list(self.timings)}

    def clear_caches(self):
        super().clear_caches()
        if hasattr(self, "prefixes"):
            self.prefixes.clear()
