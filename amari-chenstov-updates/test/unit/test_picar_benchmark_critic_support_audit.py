from types import SimpleNamespace

import torch

from numerical_experiment.picar_benchmark.critic_support_audit import (
    ZeroResidualLearner, zero_residual_target,
)
from numerical_experiment.picar_benchmark.incumbent import create


def test_zero_residual_target_uses_next_features_terminal_mask_and_twin_minimum():
    next_features = torch.tensor([[10.], [20.]])
    target = torch.tensor([1.], requires_grad=True)

    def predict(params, features, actions):
        assert params is target
        assert features is next_features
        assert torch.equal(actions, torch.zeros(2, 7))
        return {"q1": params * torch.tensor([2., 4.]), "q2": params * torch.tensor([4., 3.])}

    learner = SimpleNamespace(target=target, coordinates=SimpleNamespace(predict=predict))
    output = zero_residual_target(learner, {
        "feature": next_features - 2, "next_feature": next_features, "action": torch.ones(2, 7),
        "discount": torch.tensor([.5, 0.]), "reward": torch.tensor([1., 2.]),
    })
    assert torch.equal(output, torch.tensor([2., 2.]))
    assert not output.requires_grad


def test_audit_arm_keeps_weights_and_rng_and_changes_only_target():
    base = create(123, torch.device("cpu"))
    changed = ZeroResidualLearner(base.heads, base.recipe, 123, base.method)
    obs = {"feature": torch.zeros(96), "action": torch.zeros(7), "next_feature": torch.ones(96),
           "reward": 1., "discount": .9, "return": 2.}
    _, sampled, _ = base.design([obs])
    data, supported, _ = changed.design([obs])
    assert torch.equal(sampled.weights, supported.weights)
    assert torch.equal(supported.targets, zero_residual_target(changed, data))
    assert not torch.equal(sampled.targets, supported.targets)
    assert sampled.critic_variance == supported.critic_variance
    assert torch.equal(base.generators["targets"].get_state(), changed.generators["targets"].get_state())
