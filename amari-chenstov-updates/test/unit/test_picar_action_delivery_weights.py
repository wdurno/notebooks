from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from numerical_experiment.picar_action_delivery.weights import CachedLinear


class Linear(nn.Linear):
    def __init__(self):
        super().__init__(4, 3)
        self.requires_grad_(False)
        self.compute_dtype = torch.float32
        self.weight.quant_state = SimpleNamespace(dtype=torch.float32)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return super().forward(x)


def test_cached_multitoken_linear_preserves_arithmetic_and_single_token_dispatch(monkeypatch):
    import bitsandbytes.functional
    monkeypatch.setattr(bitsandbytes.functional, "dequantize_4bit", lambda matrix, state: matrix)
    original = Linear()
    module = CachedLinear(original)
    x = torch.randn(1, 5, 4)
    expected = F.linear(x, original.weight, original.bias)
    torch.testing.assert_close(module(x), expected, atol=0, rtol=0)
    assert original.calls == 0
    torch.testing.assert_close(module(x[:, :1]), expected[:, :1])
    assert original.calls == 1
    module.enabled = False
    torch.testing.assert_close(module(x), expected, atol=0, rtol=0)
    assert original.calls == 2
    assert "matrix" not in module.state_dict()


def test_trainable_weights_are_not_memoized(monkeypatch):
    original = Linear().requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        CachedLinear(original)
