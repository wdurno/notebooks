from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_action_delivery.parity import (
    LIMITS, feature_errors, fisher_errors, fisher_factor, predictive_kl,
)


def test_tolerances_bound_the_actual_gaussian_likelihood_not_raw_feature_units():
    old = {"mean": torch.zeros(2, 7), "q1": torch.zeros(2), "q2": torch.zeros(2)}
    new = {key: value+.125 for key, value in old.items()}
    assert predictive_kl(old, new) == pytest.approx(9*.125**2/32)
    assert predictive_kl(old, new) < LIMITS["joint_predictive_kl_max"]
    assert feature_errors(torch.ones(5), torch.ones(5))["feature_relative_l2"] == 0
    delta = feature_errors(torch.ones(5)*100, torch.ones(5)*100.1)
    assert delta["feature_relative_l2"] == pytest.approx(.001, rel=1e-3)


def test_conditional_fisher_uses_existing_ltm_chart_and_gaussian_variance():
    def predict(vector, hidden, actions):
        return {"mean": vector[0]*hidden, "q1": vector[1]*hidden[:, 0],
                "q2": vector[2]*hidden[:, 0]}
    learner = SimpleNamespace(vector=torch.ones(3), ltm=torch.arange(3),
                              coordinates=SimpleNamespace(predict=predict))
    factor = fisher_factor(learner, torch.ones(1, 7))
    assert factor.shape == (9, 3)
    torch.testing.assert_close(factor.square().sum(0), torch.tensor([7., 1., 1.])/16)
    assert fisher_errors(factor, factor)["initial_fisher_diagonal_relative"] == 0
    assert fisher_errors(factor, factor*1.01)["initial_fisher_factor_relative"] == pytest.approx(.01, rel=1e-5)
