from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import threading
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from numerical_experiment.picar.models import QwenContextEncoder
from numerical_experiment.picar_alignment_coverage.model import (
    CoverageEncoder, CoverageStudent, canonical_inputs, prefix,
)
from numerical_experiment.picar_alignment_coverage.data import TensorRows
from numerical_experiment.picar_current_context.data import CurrentContextRows
from numerical_experiment.picar_current_context import encoder as module


class Processor:
    def __init__(self, lock):
        self.lock, self.requests = lock, []

    def apply_chat_template(self, messages, **kwargs):
        assert self.lock._is_owned()
        return repr(messages)

    def __call__(self, *, text, images, padding, return_tensors, do_rescale, max_pixels):
        assert self.lock._is_owned()
        assert len(text) == len(images) == 1
        assert max_pixels == 320*240 and not do_rescale
        self.requests.append(text[0])
        tokens = [1, 1] + [2+x % 16 for x in hashlib.sha256(text[0].encode()).digest()[:8]]
        return {"input_ids": torch.tensor([tokens+[0, 0]]),
                "attention_mask": torch.tensor([[1]*len(tokens)+[0, 0]]),
                "pixel_values": pixels(images[0]), "image_grid_thw": torch.tensor([[1, 1, 2]])}


def pixels(image):
    value = image[0, 0, 0].float()
    return torch.stack((torch.stack((value, value+.125)),
                        torch.stack((value+.25, value+.375)))).bfloat16()


class Layer(nn.Module):
    attention_type = "full_attention"

    def __init__(self, dtype, lock):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor([.125, .25], dtype=dtype))
        self.lock, self.calls = lock, []

    def forward(self, x, *, attention_mask, **kwargs):
        assert self.lock._is_owned() and not self.training and not torch.is_grad_enabled()
        assert kwargs["past_key_values"] is None and kwargs["use_cache"] is False
        assert x.shape[0] == 1
        self.calls.append(x.dtype)
        return (x.cumsum(1)+self.offset,)


class Text(nn.Module):
    def __init__(self, lock):
        super().__init__()
        weights = torch.arange(64, dtype=torch.float32).reshape(32, 2)/16
        self.embed_tokens = nn.Embedding.from_pretrained(weights.bfloat16())
        self.layers = nn.ModuleList([Layer(torch.bfloat16, lock), Layer(torch.float32, lock)])
        self.norm = nn.Identity()
        self.rotary_dtypes = []

    def rotary_emb(self, x, positions):
        self.rotary_dtypes.append(x.dtype)
        return x.new_ones(1), x.new_zeros(1)


class Core(nn.Module):
    def __init__(self, lock):
        super().__init__()
        self.language_model = Text(lock)
        self.lock, self.vision_calls = lock, 0

    def get_image_features(self, values, grid, *, return_dict):
        assert self.lock._is_owned() and not self.training and not torch.is_grad_enabled()
        self.vision_calls += 1
        return SimpleNamespace(pooler_output=[values])

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def get_placeholder_mask(self, ids, x, *, image_features):
        return (ids == 1)[..., None].expand_as(x), None

    def get_rope_index(self, ids, **kwargs):
        return torch.arange(ids.shape[1])[None, None].expand(3, 1, -1), None


class Base(nn.Module):
    encode_processed = QwenContextEncoder.encode_processed
    context_length, max_context_chars, max_tokens, hidden_size = 4, 4096, 2048, 2
    selected_layers = (1,)

    def __init__(self):
        super().__init__()
        self._lock, self.provenance = threading.RLock(), {"frozenmodel": "pinned-test-revision"}
        self.processor = Processor(self._lock)
        self.qwen = nn.Module()
        self.qwen.model = Core(self._lock)
        self.qwen.config = SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=1),
            to_dict=lambda: {"merge": 1, "width": 2})
        self.evaluator_calls = []

    def _prefix_key(self, inputs):
        return None

    @staticmethod
    def _qwen_masks(text, x, attention, cache_position):
        return {"full_attention": attention}

    def forward(self, batch, *, role):
        assert self._lock._is_owned() and not torch.is_grad_enabled()
        self.evaluator_calls.append((batch, role))
        return torch.tensor([42.])


def history(batch_size=1, length=4):
    values = torch.arange(batch_size*length).reshape(batch_size, length, 1, 1, 1)/16
    return {"images": values.expand(-1, -1, 3, 2, 2).clone(),
            "executed_actions": torch.zeros(batch_size, length, 4),
            "elapsed": torch.tensor([0.]+[1.]*(length-1)).reshape(1, length, 1).repeat(batch_size, 1, 1),
            "decision_time": torch.arange(length).float()[None].repeat(batch_size, 1),
            "contexts": [[] for _ in range(batch_size)],
            "status_events": [[] for _ in range(batch_size)],
            "episode_deadline": torch.full((batch_size,), 20.)}


def counts(base):
    core = base.qwen.model
    return core.vision_calls, len(core.language_model.layers[0].calls)


def test_four_visuals_one_current_prefill_and_warm_reuse(monkeypatch):
    base, h = Base(), history()
    lengths = []

    def canonical(base, cut):
        lengths.append(cut["images"].shape[1])
        return canonical_inputs(base, cut)

    monkeypatch.setattr(module, "canonical_inputs", canonical)
    enc = module.CurrentContextEncoder(base)
    first = enc(h)
    assert first.shape == (1, 4, 3, 2) and first.dtype == torch.bfloat16
    assert not first.requires_grad and not enc.training and not base.qwen.training
    assert not any(p.requires_grad for p in enc.parameters())
    assert counts(base) == (4, 1)
    assert lengths == [4, 1, 2, 3]
    for j in range(4):
        torch.testing.assert_close(first[0, j, :-1], pixels(h["images"][0, j]), rtol=0, atol=0)
    assert torch.equal(first[:, :, -1], first[:, -1:, -1].expand(-1, 4, -1))
    text = base.qwen.model.language_model
    assert text.layers[0].calls == [torch.bfloat16]
    assert text.layers[1].calls == [torch.float32]
    assert text.rotary_dtypes == [torch.bfloat16, torch.float32]
    lengths.clear()
    torch.testing.assert_close(enc(h), first, rtol=0, atol=0)
    assert counts(base) == (4, 1) and lengths == [4]
    metrics = enc.runtime_metrics()
    assert [r["missing_prefixes"] for r in metrics["timings"]] == [1, 0]
    for row in metrics["timings"]:
        assert row["history_length"] == 4 and row["batch_size"] == 1
        assert all(row[k] >= 0 for k in ("vision_seconds", "language_seconds", "total_seconds"))
    assert metrics["timings"][-1]["language_seconds"] == 0
    first.zero_()
    assert enc(h).abs().sum() > 0
    enc.train()
    assert not enc.training and not base.training and not base.qwen.training


@pytest.mark.parametrize("change", ["instructions", "earlier_action", "status", "deadline", "elapsed", "clock"])
def test_complete_current_causal_input_invalidates_language_not_visuals(change):
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    before = enc(h)
    if change == "instructions":
        h["contexts"][0].append({"text": "turn left", "issued_at": 1.})
    elif change == "earlier_action":
        h["executed_actions"][0, 0, 0] = .5
    elif change == "status":
        h["status_events"][0].append({"text": "turning", "available_at": 2., "kind": "robot_status"})
    elif change == "deadline":
        h["episode_deadline"][0] = 30.
    elif change == "elapsed":
        h["elapsed"][0, -1, 0] = .5
    else:
        h["decision_time"][0, -1] = 3.5
    after = enc(h)
    assert counts(base) == (4, 2)
    torch.testing.assert_close(before[:, :, :-1], after[:, :, :-1], rtol=0, atol=0)
    assert not torch.equal(before[:, :, -1], after[:, :, -1])
    torch.testing.assert_close(enc(h), after, rtol=0, atol=0)
    assert counts(base) == (4, 2)


def test_future_events_do_not_change_canonical_context_or_trigger_prefill():
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    before = enc(h)
    h["contexts"][0].append({"text": "future turn", "issued_at": 10.})
    h["status_events"][0].append({"text": "future status", "available_at": 10., "kind": "robot_status"})
    torch.testing.assert_close(enc(h), before, rtol=0, atol=0)
    assert counts(base) == (4, 1)


def test_batch_is_serial_and_preserves_visual_order_and_independent_contexts():
    base, h = Base(), history(batch_size=2)
    h["images"][1, -1] = h["images"][0, -1]
    h["executed_actions"][1, 0, 0] = .5
    enc = module.CurrentContextEncoder(base)
    result = enc(h)
    assert counts(base) == (7, 2)
    assert result.shape == (2, 4, 3, 2)
    for i in range(2):
        for j in range(4):
            torch.testing.assert_close(result[i, j, :-1], pixels(h["images"][i, j]), rtol=0, atol=0)
        assert torch.equal(result[i, :, -1], result[i, -1:, -1].expand(4, -1))
    assert not torch.equal(result[0, -1, -1], result[1, -1, -1])
    assert enc.runtime_metrics()["timings"][-1]["missing_prefixes"] == 2


@pytest.mark.parametrize("change", ["provenance", "weights", "model"])
def test_frozen_model_identity_invalidates_context_cache(change):
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    enc(h)
    original_keys = set(enc.rows)
    if change == "provenance":
        base.provenance["frozenmodel"] = "another-pinned-revision"
    elif change == "weights":
        with torch.no_grad():
            base.qwen.model.language_model.layers[1].offset.add_(1.)
    else:
        base.qwen = copy.deepcopy(base.qwen, {id(base._lock): base._lock})
    enc(h)
    assert len(enc.rows) == 2 and len(set(enc.rows)-original_keys) == 1
    assert enc.counters["language_prefills"] == 2
    assert enc.counters["vision_passes"] == 8


def test_changed_old_image_only_recomputes_visuals_but_latest_image_changes_context():
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    before = enc(h)
    h["images"][0, 0] += .5
    after = enc(h)
    assert counts(base) == (5, 1)
    torch.testing.assert_close(before[:, :, -1], after[:, :, -1], rtol=0, atol=0)
    h["images"][0, -1] += .5
    enc(h)
    assert counts(base) == (6, 2)


def test_bounded_caches_eviction_clear_and_metrics_snapshots():
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    enc.visual_capacity, enc.context_capacity, enc.timing_capacity = 2, 1, 2
    expected = enc(h)
    for _ in range(3):
        torch.testing.assert_close(enc(h), expected, rtol=0, atol=0)
    h["executed_actions"][0, -1, 0] = .5
    enc(h)
    assert len(enc.visual_rows) == 2 and len(enc.rows) == 1 and len(enc.timings) == 2
    assert enc.counters["vision_evictions"] > 0 and enc.counters["context_evictions"] == 1
    metrics = enc.runtime_metrics()
    metrics["timings"][0]["batch_size"] = -1
    metrics["counters"]["language_prefills"] = -1
    assert enc.runtime_metrics()["timings"][0]["batch_size"] == 1
    assert enc.counters["language_prefills"] == 2
    enc.clear_caches()
    assert not enc.rows and not enc.visual_rows and enc.latest_grid is None
    enc(h)
    assert enc.counters["language_prefills"] == 3


def test_shared_lock_serializes_simultaneous_cold_calls():
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    barrier = threading.Barrier(2)

    def run():
        barrier.wait(timeout=5)
        return enc(h)

    with ThreadPoolExecutor(max_workers=2) as workers:
        a, b = [f.result(timeout=10) for f in [workers.submit(run), workers.submit(run)]]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert counts(base) == (4, 1)


def test_optional_visual_graph_outputs_are_private_and_language_stays_serial():
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    buffer = torch.zeros(2, 2, dtype=torch.bfloat16)

    def graph(inputs):
        assert base._lock._is_owned() and not torch.is_grad_enabled()
        buffer.copy_(inputs["pixel_values"])
        return buffer

    enc.vision_graph = graph
    first = enc(h)
    assert counts(base) == (0, 1) and enc.counters["vision_passes"] == 4
    buffer.zero_()
    torch.testing.assert_close(enc(h), first, rtol=0, atol=0)
    for j in range(4):
        torch.testing.assert_close(first[0, j, :-1], pixels(h["images"][0, j]), rtol=0, atol=0)


def test_evaluator_is_unmodified_base_path_and_does_not_populate_learner_caches():
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    torch.testing.assert_close(enc(h, role="evaluator"), torch.tensor([42.]))
    assert base.evaluator_calls[0][0] is h and base.evaluator_calls[0][1] == "evaluator"
    assert not enc.rows and not enc.visual_rows and not enc.timings
    assert counts(base) == (0, 0)


def test_live_matches_adapter_on_source_canonical_current_and_next_histories(tmp_path):
    base, h = Base(), history()
    enc = module.CurrentContextEncoder(base)
    source = CoverageEncoder(base).eval()
    store = TensorRows(tmp_path, writable=True)
    next_h = copy.deepcopy(h)
    next_h["images"] += .25
    next_h["executed_actions"][0, -1, 0] = .5
    next_h["contexts"][0].append({"text": "turn right", "issued_at": 2.})
    record = {"grid": [1, 2]}
    for current, key in ((h, "rows"), (next_h, "next_rows")):
        record[key] = []
        for j in range(4):
            with base._lock:
                row = source.row(prefix(current, j))
            record[key].append({"visual": store.put(row["image_hash"], row["visual"]),
                                "context": store.put(row["input_hash"], row["context"])})
        record["next_controls" if key == "next_rows" else "controls"] = current["executed_actions"]
        record["next_elapsed" if key == "next_rows" else "elapsed"] = current["elapsed"]
    adapter = CurrentContextRows(tmp_path)
    student = CoverageStudent(enc)
    for next_history, current in ((False, h), (True, next_h)):
        offline = adapter.semantic(record, next_history=next_history)
        live = enc(current)
        torch.testing.assert_close(live, offline, rtol=0, atol=0)
        with torch.no_grad():
            offline_result, _ = student._run(adapter.history(record, next_history=next_history), offline)
            live_result, _ = student._run({**current, "visual_grid": [1, 2]}, live)
        torch.testing.assert_close(live_result["action_mean"], offline_result["action_mean"], rtol=0, atol=0)
    row = enc.row(h)
    torch.testing.assert_close(row["context"], adapter.semantic(record)[0, -1, -1], rtol=0, atol=0)


def test_rejects_overlong_or_mismatched_visual_windows(monkeypatch):
    base, h = Base(), history(length=5)
    enc = module.CurrentContextEncoder(base)
    with pytest.raises(ValueError, match="context_length"):
        enc(h)
    with pytest.raises(ValueError, match="single history"):
        enc.row(history(batch_size=2))
    original = canonical_inputs

    def wrong_grid(base, h):
        result = original(base, h)
        result["image_grid_thw"] = torch.tensor([[1, 2, 2]])
        return result

    monkeypatch.setattr(module, "canonical_inputs", wrong_grid)
    with pytest.raises(ValueError, match="visual token grid"):
        enc(history())
