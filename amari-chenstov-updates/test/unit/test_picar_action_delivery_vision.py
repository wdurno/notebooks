from types import SimpleNamespace
import threading

import pytest
import torch
from torch import nn

from numerical_experiment.picar_action_delivery.vision import VisionGraph


def test_graph_refuses_mutable_vision_weights_before_cuda_setup():
    visual = nn.Linear(3, 3)
    base = SimpleNamespace(qwen=SimpleNamespace(model=SimpleNamespace(visual=visual)))
    with pytest.raises(ValueError, match="immutable"):
        VisionGraph(base, {})


def test_replay_updates_every_pixel_and_returns_private_output():
    graph = object.__new__(VisionGraph)
    graph.base = SimpleNamespace(_lock=threading.RLock())
    graph.grid = torch.tensor([[1, 2, 2]])
    graph.pixels = torch.zeros(4, 3)
    graph.output = torch.zeros(4, 3)
    graph.graph = SimpleNamespace(replay=lambda: graph.output.copy_(graph.pixels*2))
    inputs = {"image_grid_thw": graph.grid, "pixel_values": torch.ones(4, 3)}
    first = graph(inputs)
    second = graph({**inputs, "pixel_values": torch.ones(4, 3)*3})
    assert torch.equal(first, torch.ones(4, 3)*2)
    assert torch.equal(second, torch.ones(4, 3)*6)
    with pytest.raises(ValueError, match="grid changed"):
        graph({**inputs, "image_grid_thw": graph.grid+1})
    with pytest.raises(ValueError, match="pixel shape"):
        graph({**inputs, "pixel_values": torch.ones(1, 3)})


def test_forward_preserves_window_order_and_full_attention_block_assignment():
    seen = []

    def block(x, cu_seqlens, position_embeddings):
        seen.append(cu_seqlens.clone())
        return x+1

    graph = object.__new__(VisionGraph)
    graph.pixels = torch.arange(12.).reshape(4, 3)
    graph.window = torch.tensor([2, 0, 3, 1])
    graph.reverse = graph.window.argsort()
    graph.position = (torch.ones(4, 3), torch.zeros(4, 3))
    graph.cu_window, graph.cu_full = torch.tensor([0, 2, 4]), torch.tensor([0, 4])
    graph.visual = SimpleNamespace(patch_embed=lambda x: x, spatial_merge_unit=1,
        blocks=[block, block], fullatt_block_indexes=[1], merger=lambda x: x)
    torch.testing.assert_close(graph._forward(), graph.pixels+2, rtol=0, atol=0)
    assert [x.tolist() for x in seen] == [[0, 2, 4], [0, 4]]
