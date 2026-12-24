from types import SimpleNamespace
import threading

import pytest
import torch
from torch import nn

from numerical_experiment.picar_action_delivery import encoder as module


def request(tokens):
    return {"input_ids": torch.tensor([tokens]), "attention_mask": torch.ones(1, len(tokens), dtype=torch.long),
            "pixel_values": torch.tensor([[1., 2.]]), "image_grid_thw": torch.tensor([[1, 1, 1]])}


def test_left_padding_preserves_tokens_masks_and_image_order():
    a, b = request([2, 3]), request([4, 5, 6])
    b["pixel_values"] += 10
    joined = module.collate_inputs([a, b], 99)
    assert joined["input_ids"].tolist() == [[99, 2, 3], [4, 5, 6]]
    assert joined["attention_mask"].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert joined["pixel_values"].tolist() == [[1., 2.], [11., 12.]]
    with pytest.raises(ValueError):
        module.collate_inputs([{**a, "past_key_values": torch.ones(1)}], 99)


def history():
    return {"images": torch.ones(1, 2, 3, 2, 2), "executed_actions": torch.zeros(1, 2, 4),
            "elapsed": torch.tensor([[[0.], [1.]]]), "decision_time": torch.tensor([[0., 1.]]),
            "contexts": [[]], "status_events": [[]], "episode_deadline": torch.tensor([20.])}


def test_image_cache_does_not_validate_language_after_action_or_cue_change(monkeypatch):
    calls = {"vision": 0, "language": 0}

    def vision(pixels, grid, return_dict):
        calls["vision"] += 1
        return SimpleNamespace(pooler_output=[pixels])

    base = SimpleNamespace(context_length=4, max_context_chars=4096, hidden_size=2,
        _lock=threading.RLock(), provenance={},
        processor=SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)))
    base.qwen = SimpleNamespace(model=SimpleNamespace(get_image_features=vision,
        language_model=SimpleNamespace(embed_tokens=nn.Embedding(10, 2))),
        config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=1)))

    def canonical(base, h):
        tokens = [int(h["decision_time"][0, -1]), int(h["executed_actions"].sum()),
                  len(h["contexts"][0])]
        return request(tokens)

    def language(base, inputs, visual):
        calls["language"] += 1
        return inputs["input_ids"].float().unsqueeze(-1).expand(-1, -1, 2)

    monkeypatch.setattr(module, "canonical_inputs", canonical)
    monkeypatch.setattr(module, "encode_visual_inputs", language)
    enc = module.DeliveryEncoder(base, mode="serial_shared_vision").eval()
    h = history()
    a = enc(h)
    assert calls == {"vision": 1, "language": 2}
    torch.testing.assert_close(enc(h), a)
    assert calls == {"vision": 1, "language": 2}
    h["contexts"][0].append({"text": "turn left", "issued_at": 0.})
    b = enc(h)
    assert calls == {"vision": 1, "language": 4}
    assert not torch.equal(a[:, :, -1], b[:, :, -1])
    torch.testing.assert_close(a[:, :, :-1], b[:, :, :-1])
    h["executed_actions"][0, -1, 0] = 2.
    enc(h)
    assert calls == {"vision": 1, "language": 5}
    enc.clear_caches()
    enc(h)
    assert calls == {"vision": 2, "language": 7}
