"""CPU-only Fix11 shape, named migration, optimizer and calibration contracts."""

import copy
from dataclasses import asdict, replace
import json
import math

import pytest
import torch

from numerical_experiment.picar_alignment_coverage.archive import Archive
from numerical_experiment.picar_alignment_coverage.learner import Learner as SourceLearner
from numerical_experiment.picar_head_awac.model import Heads as SourceHeads
from numerical_experiment.picar_head_awac.likelihood import Design, fisher_factor, joint_kl
from numerical_experiment.picar_stm_shape import learner as learner_module
from numerical_experiment.picar_stm_shape.learner import Learner, Recipe, gradient_diagnostics
from numerical_experiment.picar_stm_shape.model import (
    Coordinates, Heads, SHAPES, STM_COUNTS, create_learner, remap_initial,
)
from numerical_experiment.picar_stm_shape.numerics import (
    FD_STRENGTH, calibrate, select_strength,
)


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _records(hidden=128, count=3):
    generator = torch.Generator().manual_seed(11019)
    return [{"id": f"train:{i}", "validation": False,
             "feature": torch.randn(hidden, generator=generator)*.3,
             "next_feature": torch.randn(hidden, generator=generator)*.3,
             "action": torch.randn(7, generator=generator), "reward": .2-i*.1,
             "discount": .9 if i % 2 else 0., "return": .4,
             "arrival": i, "visits": 0} for i in range(count)]


def _source(hidden=128, width=12, steps=3):
    recipe = Recipe(capacity=8, batch_size=2, rounds=1, steps=steps, rank=64,
                    action_variance=16., critic_variance=16., temperature=1.,
                    learning_rate=.001, fd_strength=FD_STRENGTH, integration_draws=2)
    heads = SourceHeads(hidden=hidden, width=width, seed=1191)
    learner = SourceLearner(heads, recipe, 1192, "td_fd")
    generator = torch.Generator().manual_seed(1193)
    factor = .01*torch.randn(len(learner.ltm), 3, generator=generator)
    learner.archive = Archive(.1+factor.square().sum(1), factor, rank=64)
    # Initial Fisher sampling has spent this stream, not the trajectory streams.
    torch.randn(11, generator=learner.generators["fisher"])
    return {"parameters": {}, "heads": copy.deepcopy(heads.state_dict()),
            "learner": learner.state_dict(), "train": _records(hidden)}, recipe


def _exact(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _exact(a, b)
    else:
        assert actual == expected


def _without_times(value):
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if not k.endswith("seconds")}
    if isinstance(value, list):
        return [_without_times(v) for v in value]
    return value


def _roundoff_close(actual, expected):
    eps = torch.finfo(expected.dtype).eps
    torch.testing.assert_close(actual, expected, rtol=16*eps, atol=eps)


@pytest.mark.parametrize("shape", SHAPES)
def test_shapes_dense_ltm_names_and_neutral_shared_rank_one_initialization(shape):
    rng = torch.get_rng_state().clone()
    original = SourceHeads(hidden=128, seed=1191)
    heads = Heads(shape, 1191)
    _exact(torch.get_rng_state(), rng)
    coordinates = Coordinates(heads)
    assert len(coordinates.indices["ltm"]) == 4193
    assert len(coordinates.indices["stm"]) == STM_COUNTS[shape]
    original_parameters = dict(original.named_parameters())
    for name, parameter in heads.named_parameters():
        assert parameter.requires_grad
        if ".ltm." in name:
            _exact(parameter, original_parameters[name])
        elif name.endswith(".stm.A"):
            _exact(parameter[:1], original_parameters[name])
        else:
            assert name.endswith(".stm.B") and not bool(parameter.count_nonzero())
    if shape == "R":
        assert not any(".stm" in name for name, _ in heads.named_parameters())
        assert not list(heads.named_buffers())
    if shape == "H2":
        assert heads.actor.stm.rank == heads.q1[0].stm.rank == heads.q2[0].stm.rank == 2
        assert heads.q1[2].stm.rank == heads.q2[2].stm.rank == 1
    for name, buffer in heads.named_buffers():
        assert name.endswith(".stm.scale") and float(buffer) == 1.
    if shape == "H1":
        _exact(heads.state_dict(), original.state_dict())


def test_appended_rows_are_module_seeded_and_pair_across_actor_and_all_head_shapes():
    a2, h2 = Heads("A2", 1191), Heads("H2", 1191)
    _exact(a2.actor.stm.A, h2.actor.stm.A)
    assert not torch.equal(h2.q1[0].stm.A[1:], h2.q2[0].stm.A[1:])
    assert not torch.equal(a2.actor.stm.A[1:], Heads("A2", 1192).actor.stm.A[1:])


@pytest.mark.parametrize("shape", SHAPES)
def test_named_remap_preserves_all_ltm_optimizer_anchor_archive_and_counters(shape):
    source, recipe = _source()
    saved = source["learner"]
    original = SourceHeads(hidden=128, seed=0)
    coordinates = Coordinates(original)
    # Distinct values make copying flattened old offsets fail conspicuously.
    saved["target"][coordinates.indices["ltm"]] += .125
    saved["moment"] = torch.arange(len(saved["moment"])).float()*.00001
    saved["anchor"] += .05
    saved.update(evaluations=17, version=3, retired=19)
    before = copy.deepcopy(source)
    cfg = replace(recipe, fd_strength=0. if shape == "R" else recipe.fd_strength)
    learner = create_learner(source, shape, cfg, 1234)
    for key in ("vector", "target", "moment"):
        expected = coordinates.parameters(saved[key])
        actual = learner.coordinates.parameters(getattr(learner, key))
        for name in actual:
            if ".ltm." in name:
                _exact(actual[name], expected[name])
            elif name.endswith(".A"):
                _exact(actual[name][:1], expected[name])
                if key == "moment":
                    assert not bool(actual[name][1:].count_nonzero())
            else:
                _exact(actual[name][:, :1], expected[name])
                assert not bool(actual[name][:, 1:].count_nonzero())
    _exact(learner.anchor, saved["anchor"])
    _exact(learner.archive.state_dict(), saved["archive"])
    assert learner.evaluations == 17 and learner.version == 3 and learner.retired == 19
    for name in learner.generators:
        paired = create_learner(source, "H1", recipe, 1234)
        _exact(learner.generators[name].get_state(), paired.generators[name].get_state())
        assert not torch.equal(learner.generators[name].get_state(), saved["rng"][name])
    _exact(source, before)


@pytest.mark.parametrize("shape", SHAPES)
def test_initial_predictions_controls_ltm_jacobians_and_fisher_factors_are_shared(shape):
    from src.robotics.actions import Calibration
    source, recipe = _source()
    original = SourceLearner(SourceHeads(hidden=128, seed=0), recipe, 0, "td_fd")
    original.load_state_dict(source["learner"])
    learner = create_learner(source, shape,
        replace(recipe, fd_strength=0. if shape == "R" else recipe.fd_strength), 1234)
    records = source["train"]
    _, design, _ = original.design(records)
    # A fresh factory intentionally resets RNG; compare at fixed model labels/design.
    draws = torch.randn((2, 7), generator=torch.Generator().manual_seed(1177))
    for record in records:
        feature, action = record["feature"].reshape(1, -1), record["action"].reshape(1, -1)
        actual = learner.coordinates.predict(learner.vector, feature, action)
        expected = original.coordinates.predict(original.vector, feature, action)
        # Shape changes shift tensor-view alignment in the flattened vector;
        # GEMV accumulation can differ by a few float32 ulps, not model/state.
        for key in actual:
            _roundoff_close(actual[key], expected[key])
        for output in (actual, expected):
            p = torch.cat((output["mean"][0], torch.zeros(1))).softmax(-1)
            control = Calibration().map_distribution(p)
            if output is actual:
                actual_control = control
            else:
                assert control == actual_control
        args = (record["feature"], design.weights[0], recipe.action_variance,
                recipe.critic_variance, draws)
        a = fisher_factor(learner.coordinates, learner.vector, *args)[learner.ltm]
        b = fisher_factor(original.coordinates, original.vector, *args)[original.ltm]
        _roundoff_close(a, b)
    # The archive was reused, not re-estimated from these check records.
    _exact(learner.archive.state_dict(), source["learner"]["archive"])


@pytest.mark.parametrize("strength", [0., FD_STRENGTH])
def test_h1_matches_source_exact_updates_retirements_and_numerical_rng(strength):
    source, recipe = _source()
    recipe = replace(recipe, fd_strength=strength)
    state = copy.deepcopy(source["learner"])
    state["recipe"] = asdict(recipe)
    original = SourceLearner(SourceHeads(hidden=128, seed=0), recipe, 0, state["method"])
    original.load_state_dict(state)
    learner = Learner(Heads("H1", 0), recipe, 0, state["method"])
    learner.load_state_dict(state)
    global_rng = torch.get_rng_state().clone()
    for acquired in (10, 11):
        expected = original.fit(source["train"], acquired)
        actual = learner.fit(source["train"], acquired)
        for key, value in expected.items():
            if key == "update_seconds":
                continue
            if key == "inner":
                for old, new in zip(value, actual[key]):
                    _exact({k: new[k] for k in old}, old)
            else:
                _exact(actual[key], value)
        original.retire(source["train"][0])
        learner.retire(source["train"][0])
        for key in ("vector", "target", "moment", "anchor", "rng", "evaluations", "version", "retired"):
            _exact(learner.state_dict()[key], original.state_dict()[key])
        _exact(learner.archive.diagonal, original.archive.diagonal)
        _exact(learner.archive.factor, original.archive.factor)
        _exact(learner.choose(source["train"][0]["feature"]),
               original.choose(source["train"][0]["feature"]))
    _exact(torch.get_rng_state(), global_rng)


@pytest.mark.parametrize("shape", SHAPES)
def test_real_three_step_fit_has_block_diagnostics_and_initial_implicit_ewc_influence(shape):
    source, recipe = _source()
    recipe = replace(recipe, fd_strength=0. if shape == "R" else recipe.fd_strength)
    learner = create_learner(source, shape, recipe, 1234)
    before = learner.state_dict()
    checks = []
    def check():
        checks.append(True)
        _exact(learner.anchor, before["anchor"])
        _exact(learner.target, before["target"])
        assert learner.version == before["version"]
    row = learner.fit(source["train"], 10, check)
    assert len(checks) == 3
    assert row["ewc"] == 0.
    assert row["ewc_proposal_difference"] > 0.
    assert row["post_step_ewc"] > 0.
    assert row["step_ltm_norm"] > 0.
    assert all(inner["ewc"] > 0 for inner in row["inner"][1:])
    assert row["stm_dimension"] == STM_COUNTS[shape]
    for inner in row["inner"]:
        assert inner["data_nll"] == pytest.approx(inner["actor_nll"]+inner["critic_nll"], rel=2e-6)
        assert inner["critic_disagreement"] >= 0. and inner["td_residual_rmse"] >= 0.
        expected_critic = .5*(inner["td_residual_rmse"]**2/recipe.critic_variance
                             + math.log(2*math.pi*recipe.critic_variance))
        assert inner["critic_nll"] == pytest.approx(expected_critic, rel=2e-6)
        assert row["target_min"] <= inner["target_mean"] <= row["target_max"]
    _exact(learner.anchor, learner.vector[learner.ltm])
    _exact(learner.target, before["target"].clone().lerp_(learner.vector, recipe.target_rate))
    _exact(learner.archive.state_dict(), before["archive"])
    if shape == "R":
        assert row["fd"] == row["fd_unit_weighted"] == row["fd_gradient_stm_norm"] == 0.
        assert row["fd_data_stm_ratio"] is None and row["data_gradient_stm_near_zero"]
        _exact(learner.generators["fd"].get_state(), before["rng"]["fd"])
    else:
        assert row["fd"] > 0. and row["fd_gradient_stm_norm"] > 0.
        assert row["data_gradient_stm_norm"] > 0.
        assert row["fd_data_stm_ratio"] == pytest.approx(row["fd_gradient_stm_norm"]/row["data_gradient_stm_norm"])
    if shape.startswith("A"):
        assert all(inner["fd_gradient_ltm_norm"] == 0. for inner in row["inner"])
    json.dumps(row, allow_nan=False)
    assert all(p.grad is None for p in learner.heads.parameters())


@pytest.mark.parametrize("shape", ["A1", "A2", "H1", "H2"])
def test_fd_gradient_matches_finite_differences_at_fixed_detached_design(shape):
    heads = Heads(shape, 1191, hidden=3, width=2).double()
    coordinates = Coordinates(heads)
    vector = coordinates.vector().requires_grad_()
    features = torch.tensor([[.2, -.1, .4], [-.3, .1, .5]], dtype=torch.float64)
    design = Design(torch.tensor([.7, 1.2], dtype=torch.float64), torch.zeros(2, dtype=torch.float64), 16., 16.)
    generator = torch.Generator().manual_seed(1122)
    probe = torch.zeros_like(vector)
    probe[coordinates.indices["stm"]] = (2*torch.randint(2, (len(coordinates.indices["stm"]),), generator=generator)-1).double()
    shift = .01*.5*probe
    draws = torch.randn((2, 2, 7), generator=generator, dtype=torch.float64)
    def penalty(v):
        kl = .5*(joint_kl(coordinates, v+shift, v-shift, features, design, draws)
                 + joint_kl(coordinates, v-shift, v+shift, features, design, draws))
        return FD_STRENGTH*(torch.tensor([.3, .8]).double().square()*kl).mean()/(.01**2*len(coordinates.indices["stm"]))
    gradient, = torch.autograd.grad(penalty(vector), vector)
    direction = torch.randn(vector.shape, generator=generator, dtype=torch.float64)
    direction /= direction.norm()
    finite_difference = (penalty(vector.detach()+1e-5*direction)-penalty(vector.detach()-1e-5*direction))/(2e-5)
    torch.testing.assert_close(gradient@direction, finite_difference, rtol=2e-6, atol=1e-9)
    if shape.startswith("A"):
        assert not bool(gradient[coordinates.indices["ltm"]].count_nonzero())
    assert gradient[coordinates.indices["stm"]].norm() > 0
    assert not design.weights.requires_grad and not design.targets.requires_grad


@pytest.mark.parametrize("shape", SHAPES)
def test_fd_off_bypasses_kl_and_matches_fd_free_td_data_objective(shape, monkeypatch):
    source, recipe = _source(hidden=3, width=2)
    recipe = replace(recipe, fd_strength=0.)
    left = create_learner(source, shape, recipe, 1234)
    right = create_learner(source, shape, recipe, 1234)
    right.method = "td_replay"
    monkeypatch.setattr(learner_module, "joint_kl", lambda *a: pytest.fail("FD-off evaluated KL"))
    a = left.fit(source["train"], 10)
    b = right.fit(source["train"], 10)
    _exact(_without_times(a), _without_times(b))
    for key in ("vector", "target", "moment", "anchor", "rng"):
        _exact(left.state_dict()[key], right.state_dict()[key])


@pytest.mark.parametrize("shape", SHAPES)
def test_interrupted_and_checkpoint_resumed_trajectory_matches_exactly(shape, tmp_path):
    source, recipe = _source(hidden=3, width=2)
    recipe = replace(recipe, fd_strength=0. if shape == "R" else recipe.fd_strength)
    reference = create_learner(source, shape, recipe, 1234)
    reference.fit(source["train"], 10)
    reference.retire(source["train"][0])
    reference.choose(source["train"][0]["feature"])
    path = tmp_path/"fixture.pt"
    torch.save(reference.state_dict(), path)
    resumed = create_learner(source, shape, recipe, 5678)
    resumed.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    before = copy.deepcopy(resumed.state_dict())
    calls = []
    def stop():
        calls.append(True)
        if len(calls) == 2:
            raise InterruptedError("second inner step")
    with pytest.raises(InterruptedError, match="second inner step"):
        resumed.fit(source["train"], 11, stop)
    _exact(resumed.state_dict(), before)
    assert type(resumed.archive) is Archive
    actual = resumed.fit(source["train"], 11)
    expected = reference.fit(source["train"], 11)
    _exact(_without_times(actual), _without_times(expected))
    _exact(resumed.state_dict(), reference.state_dict())
    resumed.retire(source["train"][1])
    reference.retire(source["train"][1])
    _exact(_without_times(resumed.state_dict()), _without_times(reference.state_dict()))
    _exact(resumed.heads.state_dict(), reference.heads.state_dict())


def test_invalid_shape_nonneutral_source_and_mismatched_state_fail_without_mutation():
    source, recipe = _source(hidden=3, width=2)
    with pytest.raises(ValueError, match="unknown STM shape"):
        Heads("bad")
    with pytest.raises(ValueError, match="fd_strength=0"):
        create_learner(source, "R", recipe, 1234)
    original = SourceHeads(hidden=3, width=2)
    old = Coordinates(original)
    changed = copy.deepcopy(source["learner"])
    b = old.parameters(changed["vector"])["actor.stm.B"]
    b[0, 0] = 1.
    with pytest.raises(ValueError, match="neutral"):
        remap_initial(changed, original, Heads("A1", 1, hidden=3, width=2), recipe, 1234)
    learner = create_learner(source, "H1", recipe, 1234)
    pristine = copy.deepcopy(learner.state_dict())
    for key, value in (("shape", "H2"), ("schema", 99), ("moment", torch.ones(1)),
                       ("target", torch.full_like(learner.target, float("nan")))):
        bad = copy.deepcopy(pristine)
        bad[key] = value
        with pytest.raises(ValueError):
            learner.load_state_dict(bad)
        _exact(learner.state_dict(), pristine)


def test_near_zero_denominator_is_flagged_and_grid_selection_is_bounded():
    diag = gradient_diagnostics(torch.zeros(4), torch.ones(4), torch.tensor([0, 1]), torch.tensor([2, 3]))
    assert diag["fd_data_stm_ratio"] is None and diag["data_gradient_stm_near_zero"]
    rows = [{"fd_strength": FD_STRENGTH*s, "healthy": True, "median_fd_data_stm_ratio": s}
            for s in (.25, 1., 4.)]
    assert select_strength(rows, .3)["fd_strength"] == FD_STRENGTH*.25
    assert select_strength(rows, 3.5)["fd_strength"] == FD_STRENGTH*4
    assert select_strength(rows, .5)["fd_strength"] == FD_STRENGTH
    assert select_strength([rows[0], rows[2]], 1.)["fd_strength"] == FD_STRENGTH*.25
    for ratio in (None, 0., 1e-15, math.inf):
        selected = select_strength(rows, ratio)
        assert selected["provisional"] and selected["fd_strength"] == FD_STRENGTH
    assert select_strength([], 1.)["provisional"]


class MemoryStore:
    def __init__(self):
        self.state = None

    def load_checkpoint(self, trusted):
        assert trusted
        return copy.deepcopy(self.state)

    def checkpoint(self, state, progress):
        self.state = copy.deepcopy(state)


def test_cached_calibration_uses_training_only_nonzero_updates_and_resumes():
    source, recipe = _source(hidden=3, width=2, steps=1)
    before = copy.deepcopy(source)
    store = MemoryStore()
    calls = []
    def stop():
        calls.append(True)
        if len(calls) == 5:
            raise InterruptedError("cached calibration interruption")
    with pytest.raises(InterruptedError):
        calibrate(source, recipe, store, stop, fits=3, warmup_fits=2)
    result = calibrate(source, recipe, store, fits=3, warmup_fits=2)
    expected = calibrate(source, recipe, None, fits=3, warmup_fits=2)
    # Timings are measured, not reproducible experimental state.
    for row, other in zip(result["candidates"], expected["candidates"]):
        _exact(_without_times(row), _without_times(other))
    assert result["recipes"] == expected["recipes"]
    assert set(result["recipes"]) == set(SHAPES)
    assert result["recipes"]["R"]["fd_strength"] == 0.
    assert result["recipes"]["H1"]["fd_strength"] == FD_STRENGTH
    assert not result["validation_used"] and result["new_observations"] == 0
    assert not result["learning_rate_changed"]
    assert len(result["candidates"]) == len(result["timings"]) == 11
    for row in result["candidates"]:
        assert row["measured_fits"] == row["nonzero_measured_fits"] == 1
        assert row["accepted_fits"] == 3 and row["healthy"]
    for shape in ("A1", "A2", "H2"):
        assert result["recipes"][shape]["fd_strength"] in {FD_STRENGTH*s for s in (.25, 1., 4.)}
    json.dumps(result, allow_nan=False)
    _exact(source, before)
    assert calibrate(source, recipe, store, fits=3, warmup_fits=2) == result
    with pytest.raises(ValueError, match="resume identity"):
        calibrate(source, replace(recipe, learning_rate=.003), store, fits=3, warmup_fits=2)
    source["train"][0]["validation"] = True
    with pytest.raises(ValueError, match="never validation"):
        calibrate(source, recipe, None, fits=3, warmup_fits=2)
