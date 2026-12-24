"""Exact-shape CUDA graphs for an immutable, single-role language prefill."""

import torch

from numerical_experiment.picar.models import _role_scope


class LanguageGraphs:
    """Every replay overwrites inputs; no past tokens or KV state are retained."""

    def __init__(self, base, *, final_token_only=False):
        self.base = base
        self.final_token_only = final_token_only
        self.text = base.qwen.model.language_model
        if self.text.has_sliding_layers:
            raise ValueError("language graphs currently require full causal attention")
        reference = self.text.embed_tokens.weight
        device, dtype = reference.device, reference.dtype
        self.embeddings = torch.zeros((1, base.max_tokens, base.hidden_size), device=device, dtype=dtype)
        width = self.text.config.hidden_size//self.text.config.num_attention_heads
        self.cos = torch.ones((3, 1, base.max_tokens, width), device=device, dtype=dtype)
        self.sin = torch.zeros_like(self.cos)
        self.cos32, self.sin32 = self.cos.float(), self.sin.float()
        attention = torch.ones((1, base.max_tokens), device=device, dtype=torch.long)
        positions = torch.arange(base.max_tokens, device=device)
        self.mask = base._qwen_masks(self.text, self.embeddings, attention, positions)["full_attention"]
        self.mask32 = base._qwen_masks(self.text, self.embeddings.float(), attention, positions)["full_attention"]
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}

    def _forward(self, length):
        x = self.embeddings[:, :length]
        kwargs = dict(position_ids=None, past_key_values=None, use_cache=False,
            cache_position=None, output_attentions=False,
            position_embeddings=(self.cos[:, :, :length], self.sin[:, :, :length]))
        for layer in self.text.layers[:self.base.selected_layers[0]]:
            mask = None if self.mask is None else self.mask[:, :, :length, :length]
            x = layer(x, attention_mask=mask, **kwargs)[0]
        x = x.float()
        kwargs["position_embeddings"] = (self.cos32[:, :, :length], self.sin32[:, :, :length])
        for layer in self.text.layers[self.base.selected_layers[0]:-1]:
            mask = None if self.mask32 is None else self.mask32[:, :, :length, :length]
            x = layer(x, attention_mask=mask, **kwargs)[0]
        layer = self.text.layers[-1]
        mask = None if self.mask32 is None else self.mask32[:, :, :length, :length]
        if self.final_token_only:
            # All preceding tokens still contribute keys and values. Only the
            # final token's pointwise MLP output is consumed by the student.
            attention, _ = layer.self_attn(layer.input_layernorm(x), attention_mask=mask, **kwargs)
            x = (x + attention)[:, -1:]
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        else:
            x = layer(x, attention_mask=mask, **kwargs)[0]
        return self.text.norm(x)[0, -1].clone()

    @torch.no_grad()
    def prepare(self, lengths, check=lambda: None):
        for length in lengths:
            if not 1 < length <= self.base.max_tokens:
                raise ValueError("graph length exceeds processed context contract")
            if length in self.graphs:
                continue
            with self.base._lock, _role_scope("learner"):
                stream = torch.cuda.Stream(device=self.embeddings.device)
                stream.wait_stream(torch.cuda.current_stream(self.embeddings.device))
                with torch.cuda.stream(stream):
                    self._forward(length)
                torch.cuda.current_stream(self.embeddings.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool):
                    output = self._forward(length)
                self.graphs[length] = (graph, output)
            check()

    @torch.no_grad()
    def __call__(self, inputs, visual):
        core = self.base.qwen.model
        device = self.embeddings.device
        ids = inputs["input_ids"].to(device)
        attention = inputs["attention_mask"].to(device)
        length = ids.shape[1]
        if length not in self.graphs or ids.shape[0] != 1 or not bool(attention.all()):
            raise ValueError("exact-shape graph was not prepared for this unpadded input")
        with self.base._lock:
            x = core.get_input_embeddings()(ids)
            image = torch.cat(visual, 0).to(x.device, x.dtype)
            mask, _ = core.get_placeholder_mask(ids, x, image_features=image)
            x = x.masked_scatter(mask, image)
            positions, _ = core.get_rope_index(ids, image_grid_thw=inputs["image_grid_thw"].to(device),
                                             attention_mask=attention)
            first = self.text.rotary_emb(x, positions)
            last = self.text.rotary_emb(x.float(), positions)
            self.embeddings[:, :length].copy_(x)
            for target, value in zip((self.cos, self.sin, self.cos32, self.sin32), (*first, *last)):
                target[:, :, :length].copy_(value)
            graph, output = self.graphs[length]
            graph.replay()
            # Replays share transient storage. Return a private result before
            # another shape is allowed to use the shared workspace.
            return output.clone()
