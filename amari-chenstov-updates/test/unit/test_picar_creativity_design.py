import math

import pytest
import torch

from numerical_experiment.picar_creativity.design import (
    calibrate_tilts,
    critic_coordinates,
    knowledge_gradient,
    local_precision,
    proposal_kl,
    proposal_probabilities,
    score_candidates,
    select_proposal,
)
from numerical_experiment.picar_head_awac.likelihood import reference_design
from numerical_experiment.picar_stm_shape.learner import Learner, Recipe
from numerical_experiment.picar_stm_shape.model import Heads
from src.robotics.actions import action_distribution_to_vector


def array(values):
    return torch.tensor(values, dtype=torch.float64)


@pytest.fixture
def target_learner():
    learner = Learner(Heads("H1", seed=31).double(), Recipe(), seed=12)
    params = learner.coordinates.parameters(learner.target)
    for i, name in enumerate(("q1", "q2"), start=1):
        for layer in (0, 2):
            params[f"{name}.{layer}.stm.B"].fill_(.11 * i)
            params[f"{name}.{layer}.ltm.bias"].fill_(.3 if layer == 2 else .1 * i)
            learner.heads.get_submodule(f"{name}.{layer}.stm").scale.fill_(.7 + i)
    return learner


def test_batched_target_coordinates_reproduce_both_heads_without_mutating_learner(target_learner):
    learner = target_learner
    generator = torch.Generator().manual_seed(17)
    states = torch.randn(2, 1, 128, dtype=torch.float64, generator=generator, requires_grad=True)
    actions = torch.randn(1, 4, 7, dtype=torch.float64, generator=generator, requires_grad=True)
    before = learner.state_dict()
    rng = torch.random.get_rng_state()
    result = critic_coordinates(learner, states, actions)
    assert result.x.shape == (2, 4, 25) and result.beta.shape == (25,)
    torch.testing.assert_close(result.x[..., 0], torch.ones_like(result.q1), rtol=0, atol=0)
    target = learner.coordinates.predict(learner.target, states.expand(2, 4, 128),
                                         actions.expand(2, 4, 7))
    online = learner.coordinates.predict(learner.vector, states.expand(2, 4, 128),
                                         actions.expand(2, 4, 7))
    for name, value, hidden in (("q1", result.q1, result.x[..., 1:13]),
                                ("q2", result.q2, result.x[..., 13:])):
        torch.testing.assert_close(value, target[name], rtol=0, atol=0)
        assert not torch.allclose(value, online[name])
        assert hidden.std() > 0
        assert not value.requires_grad and not hidden.requires_grad
    assert torch.equal(result.q_min, torch.minimum(target["q1"], target["q2"]))
    torch.testing.assert_close(result.x @ result.beta, result.q_mean, rtol=0, atol=3e-16)
    torch.testing.assert_close(result.x @ result.beta - result.disagreement, result.q_min)
    assert result.beta[0].item() == .3  # One mean-bias coordinate, even for tied biases.
    assert torch.equal(learner.coordinates.vector(), before["vector"])
    assert torch.equal(learner.target, before["target"])
    assert all(torch.equal(learner.generators[k].get_state(), v) for k, v in before["rng"].items())
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_affine_output_perturbation_and_critic_swap(target_learner):
    learner = target_learner
    state = torch.linspace(-1., 1., 128, dtype=torch.float64)
    actions = array([[1, -2, 0, 0, 0, 0, 0], [-1, 3, 0, 0, 0, 0, 0]])
    anchor = critic_coordinates(learner, state, actions)
    original = learner.target.clone()
    params = learner.coordinates.parameters(learner.target)
    d1, d2 = torch.arange(12, dtype=torch.float64) / 50, torch.arange(12, dtype=torch.float64) / -31
    params["q1.2.ltm.weight"].add_(d1)
    params["q2.2.ltm.weight"].add_(d2)
    params["q1.2.ltm.bias"].add_(.4)
    params["q2.2.ltm.bias"].sub_(.2)
    shifted = critic_coordinates(learner, state, actions)
    perturbation = torch.cat((array([.1]), d1, d2))
    torch.testing.assert_close(shifted.x, anchor.x, rtol=0, atol=0)
    torch.testing.assert_close(shifted.q_mean - anchor.disagreement - anchor.q_min,
                               anchor.x @ perturbation, rtol=0, atol=4e-16)
    assert not torch.allclose(shifted.q_min - anchor.q_min, anchor.x @ perturbation)

    old_params = learner.coordinates.parameters(original)
    for name, target in params.items():
        if name.startswith(("q1.", "q2.")):
            other = "q2" if name.startswith("q1.") else "q1"
            target.copy_(old_params[other + name[2:]])
    for layer in (0, 2):
        a, b = (learner.heads.get_submodule(f"{head}.{layer}.stm").scale for head in ("q1", "q2"))
        original_scale = a.clone()
        a.copy_(b)
        b.copy_(original_scale)
    swapped = critic_coordinates(learner, state, actions)
    torch.testing.assert_close(swapped.q1, anchor.q2, rtol=0, atol=0)
    torch.testing.assert_close(swapped.q_min, anchor.q_min, rtol=0, atol=0)
    torch.testing.assert_close(swapped.x[..., 1:13], anchor.x[..., 13:], rtol=0, atol=1e-16)

    for name, target in params.items():
        if name.startswith("q2."):
            target.copy_(params["q1" + name[2:]])
    for layer in (0, 2):
        learner.heads.get_submodule(f"q2.{layer}.stm").scale.copy_(
            learner.heads.get_submodule(f"q1.{layer}.stm").scale)
    tied = critic_coordinates(learner, state, actions)
    torch.testing.assert_close(tied.q_min, tied.q_mean, rtol=0, atol=0)
    assert not tied.disagreement.count_nonzero()


def test_anchored_minimum_gap_is_unclipped_relative_awac_log_weight(target_learner):
    learner = target_learner
    states = torch.ones(2, 128, dtype=torch.float64)
    actions = array([[3, -3, 2, -2, 1, -1, 0], [-3, 3, -2, 2, -1, 1, 0]])
    q_min = critic_coordinates(learner, states, actions).q_min
    expected_gap = (q_min[0] - q_min[1]) / 1.3
    zeros = array([0, 0])

    def design(bound):
        return reference_design(learner.coordinates, learner.target, states, actions,
                                states, zeros, zeros, zeros, torch.zeros_like(actions[:, None]),
                                method="td_fd", temperature=1.3, action_variance=16.,
                                critic_variance=16., log_weight_bound=bound)

    ordinary, diag = design(5.)
    assert diag["weight_bound_fraction"] == 0
    torch.testing.assert_close(-ordinary.weights.log().diff().item(), expected_gap.item())
    clipped, diag = design(abs(expected_gap.item()) / 5)
    assert diag["weight_bound_fraction"] > 0
    assert abs(clipped.weights.log().diff().item()) < abs(expected_gap.item())


def test_precision_empty_and_collinear_admitted_observations():
    empty = local_precision(torch.empty(0, 25))
    assert empty.matrix.dtype == torch.float64
    torch.testing.assert_close(empty.matrix, torch.eye(25, dtype=torch.float64) / 16)
    assert empty.condition.item() == 1 and empty.relative_residual.item() == empty.jitter == 0
    repeated = array([[1, 2, 0], [1, 2, 0]])
    joint = local_precision(repeated, replay_ids=("first", "second"))
    one = local_precision(repeated[:1], replay_ids=("first",))
    torch.testing.assert_close(joint.matrix - one.matrix, repeated[1:].T @ repeated[1:] / 16)
    assert joint.condition > one.condition > 1 and joint.relative_residual < 1e-14
    with pytest.raises(ValueError, match="distinct"):
        local_precision(repeated, replay_ids=("first", "first"))
    with pytest.raises(ValueError, match="distinct"):
        local_precision(repeated, replay_ids=torch.tensor([19, 19]))


def test_rank_one_forecasts_match_batched_direct_augmented_solve():
    replay = array([[[1, 2, 0], [1, 2, 0]], [[1, -1, 0], [1, 2, 0]]])
    contrasts = array([[0, 1, 0], [0, 0, 1], [0, -3, 0]])
    x = array([[[1, 2, 0], [1, 3, 0]], [[1, 0, 0], [1, -1, 0]]])
    noise = array([[16, 8], [7, 19]])
    proposal_noise = array([[20, 5], [16, 2]])
    gaps, weights = array([.1, 0, -.5]), array([.2, .3, .5])
    p = local_precision(replay, variance=noise)
    score = score_candidates(p, x, contrasts, gaps, weights, variance=proposal_noise)
    augmented = p.matrix[:, None] + x[..., None] * x[..., None, :] / proposal_noise[..., None, None]
    initial_solve = torch.linalg.solve(p.matrix, contrasts.T).mT
    augmented_solve = torch.linalg.solve(augmented, contrasts.T).mT
    v = (contrasts * initial_solve).sum(-1)
    after = (contrasts * augmented_solve).sum(-1)
    torch.testing.assert_close(p.solve(contrasts), initial_solve)
    torch.testing.assert_close(score.contrast_variance, v)
    torch.testing.assert_close(score.variance_reduction, v[:, None] - after, rtol=1e-13, atol=1e-13)
    assert not score.variance_reduction[..., 1].count_nonzero()
    assert (score.contrast_variance[..., 1] == 16).all()
    assert (score.variance_reduction >= 0).all()
    assert (score.variance_reduction <= v[:, None]).all()
    assert (score.knowledge_gain >= 0).all()
    flipped = score_candidates(p, x, -contrasts, -gaps, weights, variance=proposal_noise)
    torch.testing.assert_close(score.v, flipped.v, rtol=0, atol=0)
    torch.testing.assert_close(score.c, flipped.c, rtol=0, atol=0)


def test_nonparallel_contrasts_distinguish_precision_from_choice_value():
    p = local_precision(torch.empty(0, 3))
    candidates = array([[1, 3, 0], [1, 0, 1]])
    contrasts = array([[0, 1, 0], [0, 0, 1]])
    gaps, weights = array([100, 0]), array([.5, .5])
    scores = score_candidates(p, candidates, contrasts, gaps, weights)
    assert scores.v.argmax().item() == 0 and scores.c.argmax().item() == 1
    one = score_candidates(p, candidates, contrasts[:1], array([.5]), array([1]))
    assert one.v.argmax().item() == one.c.argmax().item() == 0


def _quadrature_kg(z, delta):
    # Independently integrate the positive tail using t = y / (1 + z).
    count, stop = 24000, 48.
    step = stop / count
    def f(i):
        y = i * step
        t = y / (1 + z)
        return y * math.exp(-z * t - t * t / 2)
    integral = step / 3 * (f(0) + f(count) + 4 * math.fsum(f(i) for i in range(1, count, 2))
                           + 2 * math.fsum(f(i) for i in range(2, count, 2)))
    return math.exp(math.log(delta) - z*z/2 - .5*math.log(2*math.pi)) * integral / (1+z)**2


@pytest.mark.parametrize("z,delta", [(0., 2.), (.25, .01), (4., 1.), (7.99, 1.), (8., 1.),
                                     (15., 1.), (37., 1.), (40., 1e300)])
def test_knowledge_gradient_matches_tail_quadrature(z, delta):
    want = _quadrature_kg(z, delta)
    result = knowledge_gradient(array([z * delta, -z * delta]), delta)
    assert want > 0
    assert result.tolist() == pytest.approx([want, want], rel=1e-10, abs=0)


def test_knowledge_gradient_zero_ties_tiny_updates_and_monotonicity():
    assert knowledge_gradient(array([0., -5., 5.]), 0.).tolist() == [0., 0., 0.]
    assert knowledge_gradient(1e308, 1e-300).item() == 0.
    assert knowledge_gradient(0., 1e-250).item() == pytest.approx(1e-250 / math.sqrt(2 * math.pi), rel=1e-12, abs=0)
    delta = array([.1, 1., 2., 10.])
    assert (knowledge_gradient(.5, delta).diff() > 0).all()


def test_proposal_bounds_masks_kl_and_exact_zero_tilt_coupling():
    scores = array([[-1., 4., float("nan"), .5, 2.]])
    mask = torch.tensor([[True, True, False, True, True]])
    mass = array([[2., 3., 100., 1., 0.]])
    before = scores.clone()
    rng = torch.random.get_rng_state()
    strength = math.log(4)
    b = proposal_probabilities(scores, 1., strength, 0., allowed=mask, baseline=mass)
    torch.testing.assert_close(b, array([[1/3, 1/2, 0, 1/6, 0]]))
    p = proposal_probabilities(scores, 1., strength, .5, allowed=mask, baseline=mass)
    assert (p[~mask] == 0).all() and p[0, 4] == 0
    relative = (p / b)[b > 0]
    assert (relative.max() / relative.min()).item() == pytest.approx(2.)
    direct = (p[b > 0] * relative.log()).sum()
    torch.testing.assert_close(proposal_kl(p, b), direct[None])
    tied = proposal_probabilities(torch.full_like(scores, .4), 1., strength, 1., allowed=mask, baseline=mass)
    torch.testing.assert_close(tied, b, rtol=0, atol=0)
    assert proposal_kl(tied, b).item() == 0
    for u in (0., .3, .5, 1 - 1e-15):
        assert torch.equal(select_proposal(tied, u), select_proposal(b, u))
    torch.testing.assert_close(scores, before, equal_nan=True, rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_selection_cdf_edges_and_entire_opposing_turn_proposals():
    p = array([[0, .25, 0, .75, 0]]).expand(3, -1)
    indices = select_proposal(p, array([0., .25, math.nextafter(1., 0.)]))
    assert indices.tolist() == [1, 3, 3]
    logits = array([[8, -8, 0, 0, 0, 0, 0], [-8, 8, 0, 0, 0, 0, 0]])
    probs = proposal_probabilities(array([0, 1]), 1., math.log(4), 1.)
    for u, expected in ((.1, -1), (.3, 1)):
        selected = logits[select_proposal(probs, u)]
        vector = action_distribution_to_vector(torch.cat((selected, array([0]))).softmax(-1))
        assert vector[2] * expected > .99


def test_calibration_matches_pooled_kl_and_preserves_unmatched_rule():
    v = array([[0., 1., .5, 80.], [.2, .4, 2., -7.], [.1, .1, 1., 7.]])
    c = array([[0., 10., 0., .1], [2., 8., .5, .2], [.4, .4, 1., 99.]])
    allowed = torch.tensor([[True, True, True, False], [True, True, True, True], [True, True, True, False]])
    baseline = array([1, 2, 1, 1])
    calibration = calibrate_tilts(v, c, allowed=allowed, baseline=baseline)
    assert calibration.matched
    assert calibration.target_mean_kl == min(.05, calibration.v.max_mean_kl, calibration.c.max_mean_kl)
    assert calibration.target_mean_kl > 0
    b = proposal_probabilities(v, 1., 0., 0., allowed=allowed, baseline=baseline)
    for rule, scores in ((calibration.v, v), (calibration.c, c)):
        assert rule.scale == pytest.approx(float(torch.quantile(scores[allowed & (scores > 0)], .95)))
        p = proposal_probabilities(scores, rule.scale, rule.strength, 1., allowed=allowed, baseline=baseline)
        actual = proposal_kl(p, b).mean().item()
        assert actual == pytest.approx(calibration.target_mean_kl, abs=1e-14)
        assert actual == pytest.approx(rule.mean_kl, abs=1e-14)
        assert 0 < rule.strength <= math.log(4)

    for constant in (torch.zeros_like(c), torch.ones_like(c)):
        unmatched = calibrate_tilts(v, constant, allowed=allowed, baseline=baseline)
        assert not unmatched.matched and unmatched.target_mean_kl is None
        assert unmatched.c.degenerate and unmatched.c.strength == unmatched.c.mean_kl == 0
        assert unmatched.v.mean_kl == pytest.approx(min(.05, unmatched.v.max_mean_kl), abs=1e-14)
        assert unmatched.v.mean_kl > 0


def test_calibration_uses_largest_attainable_common_kl_below_cap():
    v = array([[.99, 1.]])
    c = array([[0., 1.]])
    result = calibrate_tilts(v, c)
    assert result.matched and result.target_mean_kl == result.v.max_mean_kl < .05
    assert result.v.strength == math.log(4) > result.c.strength > 0
    assert result.c.mean_kl == pytest.approx(result.v.mean_kl, abs=1e-14)


def test_bad_precision_score_and_probability_inputs_fail_closed():
    with pytest.raises(ValueError, match="nonfinite|finite"):
        local_precision(array([[1, float("nan")]]))
    with pytest.raises(ValueError, match="positive"):
        local_precision(array([[1, 2]]), variance=0.)
    with pytest.raises(ValueError, match="positive"):
        local_precision(torch.empty(0, 2), variance=float("nan"))
    with pytest.raises(ValueError, match="positive"):
        local_precision(array([[1, 2]]), prior_precision=0.)
    with pytest.raises(ValueError, match="positive definite|nonpositive numerical eigenvalue"):
        local_precision(array([[1, 1]]), prior_precision=1e-40)
    p = local_precision(torch.empty(0, 2))
    with pytest.raises(ValueError, match="sum to one"):
        score_candidates(p, array([[1, 2]]), array([[1, 2]]), array([0]), array([.5]))
    with pytest.raises(ValueError, match="nonnegative"):
        knowledge_gradient(0., -1.)
    with pytest.raises(ValueError, match="finite"):
        knowledge_gradient(float("inf"), 1.)
    with pytest.raises(ValueError, match="positive.*baseline"):
        proposal_probabilities([0., 1.], 1., 1., 1., allowed=[False, False])
    with pytest.raises(ValueError, match="finite"):
        proposal_probabilities([0., float("nan")], 1., 1., 1.)
    with pytest.raises(ValueError, match="uniforms"):
        select_proposal([1.], 1.)
    with pytest.raises(ValueError, match="normalized"):
        select_proposal([.4], .3)
    with pytest.raises(ValueError, match="identical"):
        calibrate_tilts([[0., 1.]], [[0.]])
    assert math.isinf(proposal_kl([1., 0.], [0., 1.]).item())
