"""Frozen fixed-grid vision replay; retain every original visual operation."""

import torch


class VisionGraph:
    """Cache only shape-derived geometry and CUDA dispatch, never image values."""

    def __init__(self, base, inputs):
        self.base, self.visual = base, base.qwen.model.visual
        if self.visual.training or any(p.requires_grad for p in self.visual.parameters()):
            raise ValueError("vision replay requires immutable evaluation weights")
        if self.visual.config._attn_implementation != "eager":
            raise ValueError("vision replay preserves the source eager-attention contract")
        self.grid = inputs["image_grid_thw"].clone().cpu()
        if self.grid.shape != (1, 3):
            raise ValueError("vision replay requires one fixed-grid image")
        device = next(self.visual.parameters()).device
        self.pixels = torch.zeros_like(inputs["pixel_values"], device=device, dtype=self.visual.dtype)
        # Integer geometry is constant for this grid. CPU lengths avoid an
        # unnecessary GPU-to-host synchronization inside every vision block.
        rotary = self.visual.rot_pos_emb(self.grid.to(device))
        window, cumulative = self.visual.get_window_index(self.grid.to(device))
        self.window = window.to(device)
        self.reverse = torch.argsort(window).to(device)
        self.cu_window = torch.unique_consecutive(torch.tensor(cumulative, dtype=torch.int32))
        self.cu_full = torch.nn.functional.pad(
            torch.repeat_interleave(self.grid[:, 1]*self.grid[:, 2], self.grid[:, 0]).cumsum(0), (1, 0))
        count = self.pixels.shape[0]
        rotary = rotary.reshape(count//self.visual.spatial_merge_unit,
                                self.visual.spatial_merge_unit, -1)[self.window].reshape(count, -1)
        embedding = torch.cat((rotary, rotary), -1)
        self.position = (embedding.cos(), embedding.sin())
        with base._lock, torch.no_grad():
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                self._forward()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self._forward()

    def _forward(self):
        visual = self.visual
        x = visual.patch_embed(self.pixels)
        count = x.shape[0]
        x = x.reshape(count//visual.spatial_merge_unit, visual.spatial_merge_unit, -1)
        x = x[self.window].reshape(count, -1)
        for index, block in enumerate(visual.blocks):
            cumulative = self.cu_full if index in visual.fullatt_block_indexes else self.cu_window
            x = block(x, cu_seqlens=cumulative, position_embeddings=self.position)
        return visual.merger(x)[self.reverse]

    @torch.no_grad()
    def __call__(self, inputs):
        if not torch.equal(inputs["image_grid_thw"].cpu(), self.grid):
            raise ValueError("vision grid changed; no implicit image resizing")
        if inputs["pixel_values"].shape != self.pixels.shape:
            raise ValueError("vision pixel shape changed")
        with self.base._lock:
            self.pixels.copy_(inputs["pixel_values"])
            self.graph.replay()
            return self.output.clone()
