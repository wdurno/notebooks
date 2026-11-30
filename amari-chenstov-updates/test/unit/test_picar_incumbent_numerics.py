"""Fix7 CPU-only warm starts, objective integrity and exact fit recovery."""

import copy
import io
import json
import math
import random

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from numerical_experiment.picar.models import (
    ParallelAdapterLinear, STMLinear, _role_scope, build_tiny_model,
)
from numerical_experiment.picar.storage import RunStore
from numerical_experiment.picar_head_rank.reuse import load_state
from numerical_experiment.picar_phase2_rescue.model import NormalizedStudent
from numerical_experiment.picar_initialization_repair import numerics as n


class MemoryStore:
    def __init__(self):
        self.state = None
        self.writes = 0

    def load_checkpoint(self, **kwargs):
        return copy.deepcopy(self.state)

    def checkpoint(self, state, *, progress=None):
        self.state = copy.deepcopy(state)
        self.writes += 1


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def model(dtype=torch.float64):
    return NormalizedStudent(build_tiny_model(seed=73, hidden_size=4, width=8,
        depth=1, return_bins=3, context_length=3, ltm_rank=2, dtype=dtype)).eval()


def records():
    generator = torch.Generator().manual_seed(872)
    result = []
    for split in (False, True):
        for origin in ("original", "new"):
            for direction in (0, 1, 2, 7):
                index = len(result)
                q = torch.full((8,), .02, dtype=torch.float64)
                q[direction] = .86
                result.append({"id": f"observation:{index}", "episode_id": f"episode:{index}",
                    "validation": split, "origin": origin,
                    "semantic": torch.randn(1, 1 + index % 3, 8, generator=generator, dtype=torch.float64),
                    "controls": torch.randn(1, 1 + index % 3, 4, generator=generator, dtype=torch.float64) * .01,
                    "elapsed": torch.ones(1, 1 + index % 3, 1, dtype=torch.float64) * .1,
                    "teacher_probabilities": q})
    return result


def assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b)
    else:
        assert left == right


def fit(live=None, data=None, store=None, check=lambda: None, **kwargs):
    live = model() if live is None else live
    store = MemoryStore() if store is None else store
    result = n.distill(live, records() if data is None else data,
        n.representation_parameters(model()), store, check, **kwargs)
    return live, store, result


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_merge_preserves_forward_recurrence_controls_and_all_a_factors(dtype):
    incumbent = model(dtype)
    with torch.no_grad():
        for i, module in enumerate(incumbent.modules()):
            if isinstance(module, STMLinear):
                module.stm.B.fill_(.03 * (i + 1))
                module.stm.scale.fill_(.7)
    candidate = model(dtype)
    candidate.load_state_dict(incumbent.state_dict())
    source = copy.deepcopy(incumbent.state_dict())
    before = n.capture_merge_outputs(candidate, records())
    factors = {name: p.clone() for name, p in candidate.named_parameters() if name.endswith(".stm.A")}
    receipt = n.merge_stm(candidate)
    json.dumps(receipt, allow_nan=False)
    parity = n.verify_merge_equivalence(candidate, records(), before)
    assert receipt["stm_neutral"] and receipt["a_factors_preserved"]
    assert sum(row["active"] for row in receipt["modules"]) == 5
    assert parity["passed"] and parity["count"] == len(records())
    assert set(parity["max_errors"]) == {"action_mean", "return_logits", "h", "c",
                                          "probabilities", "mapped_controls"}
    for name, module in candidate.named_modules():
        if isinstance(module, STMLinear):
            assert torch.count_nonzero(module.stm.B) == 0
            assert torch.equal(module.stm.A, factors[name + ".stm.A"])
            assert not module.stm.A.requires_grad and not module.stm.B.requires_grad
    assert_equal(incumbent.state_dict(), source)
    with torch.no_grad():
        candidate.action_head.ltm.bias.add_(1.)
    with pytest.raises(ValueError, match="forward parity"):
        n.verify_merge_equivalence(candidate, records(), before)


def test_transformer_merge_preserves_all_roles_without_rank_growth():
    live = model()
    layer = next(m for m in live.encoder.modules() if isinstance(m, ParallelAdapterLinear))
    with torch.no_grad():
        layer.banks["ltm"].B.fill_(.3)
        layer.banks["stm"].A.copy_(layer.banks["ltm"].A[:1])
        layer.banks["stm"].B.fill_(.2)
    x = torch.arange(layer.in_features, dtype=torch.float64)[None]
    before = {}
    for role in ("learner", "teacher", "evaluator"):
        with _role_scope(role):
            before[role] = layer(x).detach().clone()
    a = layer.banks["stm"].A.detach().clone()
    n.merge_stm(live)
    for role in before:
        with _role_scope(role):
            torch.testing.assert_close(layer(x), before[role], **n.numerical_tolerances(x.dtype))
    assert torch.equal(a, layer.banks["stm"].A)
    assert layer.banks["ltm"].rank == 2


def test_neutral_encoder_cuda_device_marker_is_untouched_without_gpu_allocation():
    class CudaMarkedParameter(torch.nn.Parameter):
        @property
        def device(self):
            return torch.device("cuda:0")

    live = model()
    layer = next(m for m in live.encoder.modules() if isinstance(m, ParallelAdapterLinear))
    bank = layer.banks["stm"]
    # Actual storage stays on CPU. A device marker catches blanket device
    # rejection without allocating or requiring a CUDA context in unit tests.
    bank.A = CudaMarkedParameter(bank.A.detach().clone(), requires_grad=False)
    bank.B = CudaMarkedParameter(bank.B.detach().clone(), requires_grad=False)
    before = {"A": bank.A.detach().clone(), "B": bank.B.detach().clone()}
    pointers = bank.A.data_ptr(), bank.B.data_ptr()
    receipt = n.merge_stm(live)
    assert bank.A.device.type == bank.B.device.type == "cuda"
    assert pointers == (bank.A.data_ptr(), bank.B.data_ptr())
    assert torch.equal(before["A"], bank.A) and torch.equal(before["B"], bank.B)
    assert any(row.get("device") == "cuda:0" and row["untouched"] for row in receipt["modules"])
    json.dumps(receipt, allow_nan=False)
    pristine = n.representation_parameters(live)
    store = MemoryStore()
    summary = n.distill(live, records(), pristine, store, lambda: None, max_epochs=1)
    assert summary["stm_neutral"]
    assert torch.equal(before["A"], bank.A) and torch.equal(before["B"], bank.B)


def test_unrepresentable_transformer_merge_fails_without_partial_mutation():
    live = model()
    layer = next(m for m in live.encoder.modules() if isinstance(m, ParallelAdapterLinear))
    with torch.no_grad():
        layer.banks["ltm"].A.zero_()
        layer.banks["ltm"].B.zero_()
        layer.banks["ltm"].A[:, :2] = torch.eye(2)
        layer.banks["ltm"].B[:2] = torch.eye(2)
        layer.banks["stm"].A.zero_()
        layer.banks["stm"].B.zero_()
        layer.banks["stm"].A[0, 2] = 1.
        layer.banks["stm"].B[2, 0] = 1.
        live.projection.stm.B.fill_(.4)
    before = copy.deepcopy(live.state_dict())
    with pytest.raises(ValueError, match="existing LTM rank"):
        n.merge_stm(live)
    assert_equal(live.state_dict(), before)


def test_only_declared_ltm_trains_and_epoch_zero_is_incumbent():
    live = model()
    before = {name: p.detach().clone() for name, p in live.named_parameters()}
    store = MemoryStore()
    calls = []

    def scope():
        names = [name for name, p in live.named_parameters() if p.requires_grad]
        calls.append(names)
        assert names == store.state["trainable_parameters"]
        assert all(name.startswith(("projection.", "recurrent.", "action_head.")) and ".ltm." in name
                   for name in names)

    _, store, summary = fit(live=live, store=store, check=scope, max_epochs=2, batch_size=3)
    after = dict(live.named_parameters())
    trained = summary["trainable_parameters"]
    assert calls and summary["stm_neutral"] and not summary["initial_pi_used"]
    assert any(not torch.equal(before[name], after[name]) for name in trained)
    assert all(torch.equal(before[name], after[name]) for name in before if name not in trained)
    assert not any(p.requires_grad for p in live.parameters())
    assert_equal(store.state["epoch_checkpoints"][0]["parameters"], n.representation_parameters(model()))
    assert [s["epoch"] for s in store.state["epoch_checkpoints"]] == [0, 1, 2]
    assert_equal(n.representation_parameters(live), store.state["selected_parameters"])
    assert_equal(store.state["parameters"], store.state["epoch_checkpoints"][-1]["parameters"])


def test_duplicate_ids_have_no_extra_weight_and_full_batch_is_unique_mean_kl():
    data = records()
    # Deliberately unbalanced original/new counts: no origin/direction balancing.
    data = [r for r in data if r["validation"] or r["origin"] == "original" or r["id"] == "observation:4"]
    duplicate = data + [copy.deepcopy(data[0])] * 5
    live, store, summary = fit(data=data, max_epochs=1, batch_size=100, seed=91)
    _, copied, _ = fit(data=duplicate, max_epochs=1, batch_size=100, seed=91)
    assert_equal(store.state["parameters"], copied.state["parameters"])
    assert_equal(store.state["optimizer"], copied.state["optimizer"])
    assert summary["exposures"] == summary["train_count"] == 5
    assert summary["original_exposures"] == 4 and summary["new_exposures"] == 1
    expected = model()
    expected.requires_grad_(False)
    parameters = []
    for name, p in expected.named_parameters():
        if name in summary["trainable_parameters"]:
            parameters.append(p.requires_grad_(True))
    optimizer = torch.optim.Adam(parameters, lr=.001)
    losses = []
    for record in data:
        if not record["validation"]:
            output = expected._run({"executed_actions": record["controls"], "elapsed": record["elapsed"]},
                                   record["semantic"])[0]["action_mean"]
            logp = torch.cat((output, output.new_zeros((1, 1))), -1).log_softmax(-1)
            losses.append(F.kl_div(logp, record["teacher_probabilities"][None], reduction="batchmean"))
    loss = torch.stack(losses).mean()
    loss.backward()
    optimizer.step()
    assert math.isclose(float(loss.detach()), summary["curves"][0]["train_kl"], abs_tol=1e-12)
    for name, value in store.state["parameters"].items():
        torch.testing.assert_close(value, n.representation_parameters(expected)[name], rtol=0, atol=1e-16)
    assert live.encoder.publication > 0


@pytest.mark.parametrize("boundary", ["epoch0", "minibatch", "last_minibatch", "epoch", "final_epoch", "selection"])
def test_forced_resume_matches_model_adam_rng_exposures_and_all_epochs(boundary):
    _, uninterrupted, expected = fit(max_epochs=2, batch_size=3, seed=671)
    interrupted = MemoryStore()

    def stop():
        state = interrupted.state
        hit = {"epoch0": state["epoch"] == 0 and state["steps"] == 0,
               "minibatch": state["epoch"] == 0 and state["cursor"] == 3,
               "last_minibatch": state["epoch"] == 0 and state["cursor"] == 8,
               "epoch": state["epoch"] == 1 and state["cursor"] == 0,
               "final_epoch": state["epoch"] == 2 and not state["done"],
               "selection": state["done"]}[boundary]
        if hit:
            raise InterruptedError("forced checkpoint boundary")

    with pytest.raises(InterruptedError):
        fit(store=interrupted, check=stop, max_epochs=2, batch_size=3, seed=671)
    buffer = io.BytesIO()
    torch.save(interrupted.state, buffer)
    buffer.seek(0)
    interrupted.state = torch.load(buffer, map_location="cpu", weights_only=True)
    random.seed(996)
    np.random.seed(421)
    torch.random.default_generator.manual_seed(221)
    restored, interrupted, actual = fit(store=interrupted, max_epochs=2, batch_size=3, seed=671)
    for key in ("parameters", "selected_parameters", "optimizer", "rng", "order_rng", "curves",
                "epoch_checkpoints", "steps", "exposures", "original_exposures", "new_exposures"):
        assert_equal(uninterrupted.state[key], interrupted.state[key])
    assert_equal(n.representation_parameters(restored), interrupted.state["selected_parameters"])
    assert_equal({k: v for k, v in expected.items() if k != "seconds"},
                 {k: v for k, v in actual.items() if k != "seconds"})
    writes = interrupted.writes
    _, _, repeated = fit(store=interrupted, max_epochs=2, batch_size=3, seed=671)
    assert_equal(actual, repeated)
    assert interrupted.writes == writes


def test_original_retention_new_directional_curves_and_all_losses_are_finite():
    _, store, summary = fit(max_epochs=3, batch_size=8)
    curves = summary["curves"]
    assert len(curves) == 4 and curves[-1]["train_kl"] < curves[0]["train_kl"]
    for row in curves:
        assert all(value is None or math.isfinite(value) for value in row.values())
        assert row["validation_count"] == 8
        for split in ("train", "validation"):
            original, new = row[split + "_original_kl"], row[split + "_new_kl"]
            assert row[split + "_kl"] == pytest.approx((original + new) / 2)
            for origin in ("original", "new"):
                for direction in ("left", "right", "straight", "stop"):
                    prefix = f"{split}_{origin}_{direction}_"
                    assert row[prefix + "count"] == 1
                    assert math.isfinite(row[prefix + "kl"])
                    assert row[prefix + "agreement"] in (0., 1.)
    best = min(curves, key=lambda r: r["validation_kl"])
    assert summary["selected_epoch"] == best["epoch"]
    assert summary["exposures"] == 3 * 8
    assert summary["original_train_count"] == summary["new_train_count"] == 4
    assert summary["original_validation_count"] == summary["new_validation_count"] == 4
    assert_equal(store.state["selected_parameters"], store.state["epoch_checkpoints"][best["epoch"]]["parameters"])


def test_fixed_covariates_and_sparse_targets_have_no_gradients_or_mutation():
    data = records()
    for record in data:
        direction = int(record["teacher_probabilities"].argmax())
        record["teacher_probabilities"].zero_()[direction] = 1.
        for key in ("semantic", "controls", "elapsed", "teacher_probabilities"):
            record[key].requires_grad_(True)
    before = copy.deepcopy(data)
    _, _, summary = fit(data=data, max_epochs=1)
    assert all(math.isfinite(row["train_kl"]) for row in summary["curves"])
    assert_equal(data, before)
    assert all(record[key].grad is None for record in data
               for key in ("semantic", "controls", "elapsed", "teacher_probabilities"))


def test_zero_pass_diagnostic_saves_incumbent_selection_without_optimizer_steps():
    _, store, summary = fit(max_epochs=0)
    assert summary["selected_epoch"] == summary["exposures"] == summary["steps"] == 0
    assert len(summary["curves"]) == 1
    assert_equal(store.state["selected_parameters"], n.representation_parameters(model()))


def test_weights_only_rng_encoding_preserves_numpy_cached_gaussian_and_draws():
    random.seed(478)
    np.random.seed(289)
    torch.random.default_generator.manual_seed(129)
    np.random.normal()  # Exercise RandomState's cached second Gaussian.
    encoded = n._rng_state()
    assert encoded["numpy"]["has_gauss"] == 1
    expected = (random.random(), np.random.normal(size=5), np.random.randint(0, 100, size=5), torch.rand(5))
    buffer = io.BytesIO()
    torch.save(encoded, buffer)
    buffer.seek(0)
    n._restore_rng(torch.load(buffer, weights_only=True))
    actual = (random.random(), np.random.normal(size=5), np.random.randint(0, 100, size=5), torch.rand(5))
    assert_equal(expected, actual)


def test_patience_requires_six_epochs_and_keeps_earliest_tied_checkpoint(monkeypatch):
    original = n._assessment

    def tied(*args):
        row = original(*args)
        if row["kl"] is not None:
            row["kl"] = 1.
        return row

    monkeypatch.setattr(n, "_assessment", tied)
    _, store, summary = fit(max_epochs=12, batch_size=100)
    assert store.state["epoch"] == 6
    assert summary["selected_epoch"] == 0
    assert len(summary["curves"]) == len(store.state["epoch_checkpoints"]) == 7


def test_configurable_patience_is_recorded_and_resumable(monkeypatch):
    original = n._assessment
    def tied(*args):
        row = original(*args)
        if row["kl"] is not None:
            row["kl"] = 1.
        return row
    monkeypatch.setattr(n, "_assessment", tied)
    _, store, summary = fit(max_epochs=12, min_epochs=9, patience=7, batch_size=100)
    assert store.state["epoch"] == 9 and summary["selected_epoch"] == 0
    assert summary["protocol"]["min_epochs"] == 9 and summary["protocol"]["patience"] == 7
    with pytest.raises(ValueError, match="resume identity"):
        fit(store=store, max_epochs=12, min_epochs=10, patience=7, batch_size=100)


def test_explicit_default_patience_preserves_exact_original_trajectory():
    _, implicit, a = fit(max_epochs=2, batch_size=3)
    _, explicit, b = fit(max_epochs=2, batch_size=3, min_epochs=6, patience=4)
    for key in ("identity", "parameters", "selected_parameters", "optimizer", "curves", "rng", "exposures"):
        assert_equal(implicit.state[key], explicit.state[key])
    assert a["curves"] == b["curves"]


@pytest.mark.parametrize("defect", ["conflicting_id", "split", "origin", "probabilities", "nonfinite", "shape"])
def test_invalid_records_fail_before_training_or_checkpoint(defect):
    data = records()
    if defect == "conflicting_id":
        data.append(copy.deepcopy(data[0]))
        data[-1]["controls"].add_(1.)
    elif defect == "split":
        data[-1]["episode_id"] = data[0]["episode_id"]
    elif defect == "origin":
        data[0]["origin"] = "unknown"
    elif defect == "probabilities":
        data[0]["teacher_probabilities"].mul_(.5)
    elif defect == "nonfinite":
        data[0]["semantic"].fill_(float("nan"))
    else:
        data[0]["elapsed"] = torch.ones(1, 2, 1)
    live, store = model(), MemoryStore()
    before = copy.deepcopy(live.state_dict())
    with pytest.raises(ValueError):
        fit(live=live, data=data, store=store, max_epochs=1)
    assert store.writes == 0
    assert_equal(live.state_dict(), before)


@pytest.mark.parametrize("changed", ["target", "semantic", "split", "protocol", "pristine"])
def test_resume_rejects_changed_scientific_inputs(changed):
    _, store, _ = fit(max_epochs=1)
    data, pristine, kwargs = records(), n.representation_parameters(model()), {"max_epochs": 1}
    if changed == "target":
        data[0]["teacher_probabilities"] = data[0]["teacher_probabilities"].roll(1)
    elif changed == "semantic":
        data[0]["semantic"].add_(.1)
    elif changed == "split":
        data[0]["validation"] = True
    elif changed == "protocol":
        kwargs["learning_rate"] = .002
    else:
        pristine["action_head.ltm.bias"].add_(.1)
    writes = store.writes
    with pytest.raises(ValueError, match="resume identity"):
        n.distill(model(), data, pristine, store, lambda: None, **kwargs)
    assert store.writes == writes


def test_active_stm_cannot_be_silently_zeroed_by_distillation():
    live = model()
    with torch.no_grad():
        live.action_head.stm.B.fill_(.3)
    store = MemoryStore()
    with pytest.raises(ValueError, match="must be merged"):
        n.distill(live, records(), n.representation_parameters(live), store, lambda: None, max_epochs=1)
    assert store.writes == 0
    n.merge_stm(live)
    summary = n.distill(live, records(), n.representation_parameters(live), store, lambda: None, max_epochs=1)
    assert summary["stm_neutral"]


def test_real_store_roundtrip_and_completed_resume_is_read_only(tmp_path):
    root = tmp_path / "fit"
    with RunStore(root, {"fix7": "numerics"}, checkpoint_policy="journal-v1") as store:
        live = model()
        summary = n.distill(live, records(), n.representation_parameters(live), store,
                            lambda: None, max_epochs=1, batch_size=3)
        store.complete(summary)
    # This is the campaign's sealed-source path, not RunStore's trusted loader.
    sealed = load_state(root)
    assert_equal(sealed["selected_parameters"], n.representation_parameters(live))
    assert sealed["summary"] == summary
    assert [epoch["epoch"] for epoch in sealed["epoch_checkpoints"]] == [0, 1]
    with RunStore(root, {"fix7": "numerics"}, resume=True, checkpoint_policy="journal-v1") as store:
        def forbidden(*args, **kwargs):
            raise AssertionError("completed resume attempted to write")

        store.checkpoint = forbidden
        restored = model()
        resumed = n.distill(restored, records(), n.representation_parameters(restored), store,
                            forbidden, max_epochs=1, batch_size=3)
    assert_equal(summary, resumed)


def test_extended_fit_reader_checks_operation_size_and_state_checksum(tmp_path, monkeypatch):
    root = tmp_path / "extended"
    with RunStore(root, {"test": "extended reader"}, checkpoint_policy="journal-v1") as store:
        store.checkpoint({"epochs": [torch.ones(3)]})
        store.complete({"operation": "distillation"})
    assert torch.equal(n.load_distillation(root)["epochs"][0], torch.ones(3))
    monkeypatch.setattr(n, "MAX_DISTILLATION_BYTES", 1)
    with pytest.raises(ValueError, match="read bound"):
        n.load_distillation(root)
