import pytest
import torch
from torch.nn import functional as nnf

from mnist_experiment.elfving_representations.numerics import (
    diagnostics,
    penalty,
    prepare_target_oracle,
)


def _randn(*shapes):
    rng = torch.Generator().manual_seed(21)
    return tuple(torch.randn(shape, generator=rng, dtype=torch.float64) for shape in shapes)


def _batch():
    return _randn((8, 3), (4, 3), (4, 3), (4, 2), (8, 2))


def _loss(arm, batch, epsilon=1e-6):
    support, left, right, gaps, target = batch
    return penalty(arm, support, left, right, gaps, epsilon=epsilon, target=target)


def test_baseline_is_constant_and_active_arithmetic_is_float64():
    (support,) = _randn((8, 3))
    support = support.float().requires_grad_()
    baseline = penalty("A", support)
    assert baseline.shape == () and baseline.item() == 0 and not baseline.requires_grad
    loss = penalty("C", support)
    assert loss.shape == () and loss.dtype == torch.float64 and loss.device == support.device
    (grad,) = torch.autograd.grad(loss, support)
    assert grad.dtype == torch.float32 and grad.isfinite().all() and grad.norm() > 0


def test_b_uses_off_diagonal_mean_and_raw_variance_floor():
    u = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    v = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    support = torch.stack((u, 0.1 * u, v + 7), dim=1).requires_grad_()
    loss = penalty("B", support, variance_floor=0.04)
    # Only the first two columns correlate, at 0.1 / sqrt(0.04) = 0.5.
    assert loss.item() == pytest.approx(2 * 0.5**2 / 6)
    assert diagnostics(support, variance_floor=0.04)["variance_floor_hits"] == 1
    scalar_loss = penalty("B", support[:, :1])
    assert scalar_loss.item() == 0
    (grad,) = torch.autograd.grad(scalar_loss, support)
    assert torch.count_nonzero(grad) == 0


@pytest.mark.parametrize("epsilon", [0.0, 0.2])
def test_objectives_against_direct_head_and_minimum_norm_references(epsilon):
    support, left, right, gaps, target = batch = _batch()
    z = support - support.mean(dim=0)
    y = target - target.mean(dim=0)
    c = (left - right).T
    m, d = z.shape
    scale_sq = z.square().mean()
    gram = z.T @ z + m * scale_sq * epsilon * torch.eye(d, dtype=z.dtype)
    w = z @ torch.linalg.solve(gram, c)
    w_star = torch.linalg.lstsq(y.T, gaps.T, driver="gelsd").solution
    prediction = (y.T @ w).T
    gap_error_weights = torch.linalg.lstsq(y.T, (prediction - gaps).T, driver="gelsd").solution
    expected = {
        "C": -torch.linalg.slogdet(gram / (m * scale_sq)).logabsdet / d,
        "D": c.square().mean() / scale_sq,
        "E": m * w.square().sum(dim=0).mean(),
        "F": m * (w - w_star).square().sum(dim=0).mean(),
        "G": m * gap_error_weights.square().sum(dim=0).mean(),
    }
    for arm, value in expected.items():
        torch.testing.assert_close(_loss(arm, batch, epsilon), value, atol=1e-12, rtol=1e-12)
    report = diagnostics(support, left, right, gaps, epsilon=epsilon, target=target)
    torch.testing.assert_close(report["predicted_gaps"], prediction)
    torch.testing.assert_close(report["f"].mean(), expected["F"])
    torch.testing.assert_close(report["g"].mean(), expected["G"])
    torch.testing.assert_close(report["f"], report["g"] + report["orthogonal_energy"])
    assert report["solve_relative_residual"].max() < 1e-12
    if epsilon == 0:
        fitted = torch.linalg.lstsq(torch.cat((torch.ones_like(z[:, :1]), support), dim=1), target)
        torch.testing.assert_close(prediction, (left - right) @ fitted.solution[1:])
    else:
        leverage = (c * torch.linalg.solve(gram, c)).sum(dim=0).mean() * m
        assert leverage > expected["E"]


@pytest.mark.parametrize("arm", tuple("BCDEFG"))
def test_pair_reversal_and_column_translation(arm):
    support, left, right, gaps, target = batch = _batch()
    feature_offset = support.new_tensor([7.0, -3.0, 1.0])
    target_offset = target.new_tensor([-17.0, 2.0])
    shifted = (support + feature_offset, right + feature_offset, left + feature_offset,
               -gaps, target + target_offset)
    torch.testing.assert_close(_loss(arm, batch), _loss(arm, shifted), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("arm", tuple("CDEFG"))
def test_uniform_scale_invariance_does_not_use_variance_floor(arm):
    support, left, right, gaps, target = batch = _batch()
    # The raw variance here is many orders of magnitude below B's floor.
    scaled = (support * 1e-14, left * 1e-14, right * 1e-14, gaps, target)
    torch.testing.assert_close(_loss(arm, batch), _loss(arm, scaled), atol=1e-12, rtol=1e-12)
    assert diagnostics(scaled[0])["near_zero_scale"]


def test_zero_gap_and_shared_remix_checks():
    support, left, right, gaps, target = _batch()
    zeros = torch.zeros_like(gaps)
    torch.testing.assert_close(penalty("F", support, left, right, zeros, target=target),
                               penalty("E", support, left, right))
    remix = target.new_tensor([[1.0, 3.0], [-2.0, 0.1]])
    query_target = target[:gaps.shape[0]]
    remodeled = (target @ remix, (query_target + gaps) @ remix, query_target @ remix, gaps, target)
    assert _loss("F", remodeled, epsilon=0).item() < 1e-28
    assert _loss("G", remodeled, epsilon=0).item() < 1e-28
    assert _loss("F", remodeled, epsilon=0.2).item() > 1e-4
    plain = (target, query_target + gaps, query_target, gaps, target)
    torch.testing.assert_close(_loss("E", remodeled, epsilon=0), _loss("E", plain, epsilon=0))


def test_nuisance_counterexample_and_exact_fit_excess():
    target = torch.tensor([[-1.0], [-1.0], [1.0], [1.0]], dtype=torch.float64)
    nuisance = target.new_tensor([[-1.0], [1.0], [-1.0], [1.0]])
    gap = target.new_ones(1, 1)
    right = torch.zeros_like(gap)
    alpha = 2.0
    mixed = (target + alpha * nuisance, gap, right, gap, target)
    assert _loss("E", mixed, epsilon=0).item() == pytest.approx(1 / (1 + alpha**2))
    assert _loss("F", mixed, epsilon=0).item() == pytest.approx(alpha**2 / (1 + alpha**2))
    # Dropping the useful motion feature makes the fixed-handwriting gap invisible.
    assert _loss("G", (nuisance, right, right, gap, target), epsilon=0).item() == pytest.approx(1)
    assert _loss("G", (target, gap, right, gap, target), epsilon=0).item() < 1e-28

    features = torch.cat((target, nuisance), dim=1)
    query = target.new_tensor([[1.0, 2.0]])
    report = diagnostics(features, query, torch.zeros_like(query), gap, epsilon=0, target=target)
    torch.testing.assert_close(report["predicted_gaps"], gap)
    assert report["g"].item() < 1e-28
    torch.testing.assert_close(report["f"], report["weight_energy"] - report["oracle_energy"])


def test_independent_empirical_pairs_give_two_times_feature_dimension():
    (support,) = _randn((7, 3))
    m, d = support.shape
    left = support.repeat_interleave(m, dim=0)
    right = support.repeat((m, 1))
    assert penalty("E", support, left, right, epsilon=0).item() == pytest.approx(2 * d)


def test_singular_support_and_unsupported_target_gaps():
    x = torch.arange(6, dtype=torch.float64)
    support = torch.stack((x, 2 * x), dim=1)
    left = support.new_tensor([[1.0, 2.0], [2.0, -1.0], [0.0, 0.0]])
    right = torch.zeros_like(left)
    gaps = left.clone()
    assert torch.isfinite(penalty("E", support, left, right))
    with pytest.raises(ValueError, match="undamped.*full column rank"):
        penalty("E", support, left, right, epsilon=0)
    for arm in ("F", "G"):
        with pytest.raises(ValueError, match="target.*full column rank"):
            penalty(arm, support, left, right, gaps, target=support)
    report = diagnostics(support, left, right, gaps, target=support)
    assert report["feature_rank"] == report["target_rank"] == 1
    assert report["feature_rank_tighter"] == report["feature_rank_looser"] == 1
    assert report["feature_effective_rank"].item() == pytest.approx(1)
    assert report["feature_condition"].isinf()
    torch.testing.assert_close(report["out_of_span_fraction"], x.new_tensor([0.0, 1.0, 0.0]))
    assert report["target_gap_supported"].tolist() == [True, False, True]
    assert report["g"].isnan().tolist() == [False, True, False]
    assert report["f"].isnan().tolist() == [False, True, False]


def test_constant_support_is_detected_before_normalizing():
    support, left, right, gaps, target = _batch()
    support = torch.full_like(support, 0.1)
    assert penalty("B", support).item() == 0
    for arm in "CDEFG":
        with pytest.raises(ValueError, match="feature scale is vanishing"):
            _loss(arm, (support, left, right, gaps, target))
    report = diagnostics(support)
    assert report["collapsed"] and report["near_zero_scale"]
    assert report["feature_scale"] == report["feature_rank"] == report["feature_effective_rank"] == 0


def test_cached_target_keeps_gaps_raw_and_matches_feature_gradients():
    support, left, right, gaps, target = _batch()
    support.requires_grad_()
    left.requires_grad_()
    right.requires_grad_()
    target.requires_grad_()
    gaps.requires_grad_()
    oracle = prepare_target_oracle(target)
    assert not oracle.q.requires_grad and not oracle.r.requires_grad
    inputs = (support, left, right, target, gaps)
    for arm in "FG":
        for query_gaps in (gaps, gaps + 2):
            raw = penalty(arm, support, left, right, query_gaps, target=target)
            cached = penalty(arm, support, left, right, query_gaps, target=oracle)
            torch.testing.assert_close(raw, cached)
            raw_grad = torch.autograd.grad(raw, inputs, allow_unused=True)
            cached_grad = torch.autograd.grad(cached, inputs, allow_unused=True)
            assert raw_grad[3:] == cached_grad[3:] == (None, None)
            for gradient, reference in zip(raw_grad[:3], cached_grad[:3]):
                torch.testing.assert_close(gradient, reference)


def test_decomposition_gradients_match_explicit_orthogonal_energy():
    support, left, right, gaps, target = batch = _batch()
    features = (support.requires_grad_(), left.requires_grad_(), right.requires_grad_())
    epsilon = 0.1
    z = support - support.mean(dim=0)
    m, d = z.shape
    gram = z.T @ z + m * z.square().mean() * epsilon * torch.eye(d, dtype=z.dtype)
    w = z @ torch.linalg.solve(gram, (left - right).T)
    q = torch.linalg.qr(target - target.mean(dim=0)).Q
    residual = m * (w - q @ (q.T @ w)).square().sum(dim=0).mean()
    loss_f, loss_g = (_loss(arm, batch, epsilon) for arm in "FG")
    torch.testing.assert_close(loss_f, loss_g + residual)
    grad_f, grad_g, grad_residual = (
        torch.autograd.grad(loss, features) for loss in (loss_f, loss_g, residual)
    )
    for f, g, r in zip(grad_f, grad_g, grad_residual):
        torch.testing.assert_close(f, g + r, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("arm", tuple("BCDEFG"))
def test_whole_encoder_directional_gradient(arm):
    inputs, kernel, direction, head, stm, target, gaps = _randn(
        (16, 1, 3, 3), (3, 1, 2, 2), (3, 1, 2, 2), (3, 2), (3, 2), (8, 2), (4, 2)
    )
    kernel.requires_grad_()
    head.requires_grad_()
    stm.requires_grad_()
    direction /= direction.norm()

    def encode_and_penalize(params):
        encoded = nnf.conv2d(inputs, params).tanh().mean(dim=(2, 3))
        support, left, right = encoded.split((8, 4, 4))
        loss = penalty(arm, support, left, right, gaps, target=target, epsilon=0.03)
        return loss, (support, left, right)

    loss, (support, left, right) = encode_and_penalize(kernel)
    task = (support @ (head + stm) - target).square().mean()
    task_head_grads = torch.autograd.grad(task, (head, stm))
    assert all(g.norm() > 0 for g in task_head_grads)
    grad_kernel, grad_head, grad_stm, grad_support, grad_left, grad_right = torch.autograd.grad(
        loss, (kernel, head, stm, support, left, right), allow_unused=True
    )
    assert grad_head is grad_stm is None
    assert grad_support.norm() > 0
    if arm in "DEFG":
        assert grad_left.norm() > 0
        torch.testing.assert_close(grad_left, -grad_right)
    step = 1e-6
    with torch.no_grad():
        plus = encode_and_penalize(kernel + step * direction)[0]
        minus = encode_and_penalize(kernel - step * direction)[0]
    derivative = (grad_kernel * direction).sum()
    assert derivative.abs() > 1e-6
    torch.testing.assert_close(derivative, (plus - minus) / (2 * step), atol=1e-8, rtol=1e-6)
