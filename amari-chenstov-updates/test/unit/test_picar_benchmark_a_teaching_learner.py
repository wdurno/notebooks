"""Correction precision must describe the same NLL, Fisher and FD model."""

import copy
from dataclasses import replace

import pytest
import torch

from numerical_experiment.picar_benchmark import incumbent, phase3_a_actions as actions
from numerical_experiment.picar_benchmark.a_teaching_learner import Agent, correction_design
from numerical_experiment.picar_benchmark.phase3_a_learner import RepairedIncumbent
from numerical_experiment.picar_benchmark.phase3_screen import same
from numerical_experiment.picar_benchmark.phase3_types import Frame, Transition
from numerical_experiment.picar_head_awac.likelihood import Design, data_loss, fisher_factor, joint_kl


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def initial():
    return incumbent.create(123, torch.device("cpu")).state_dict()


def transition(i, coached=False):
    def frame(t):
        return Frame("stop", torch.linspace(-.5, .5, 192).reshape(2, 96) + t / 20,
                     torch.tensor([[.1, .65], [0., 0.]]), .1, None, float(t))
    source = "supervisor" if coached else "policy_sample"
    proposal = actions.propose(frame(i), torch.linspace(-.3, .7, 7), source=source)
    return Transition(frame(i), proposal.control, frame(i + 1), .02, .98, coached,
                      proposal.residual, source)


def test_precision_is_normalized_and_gradient_is_supervised_increment():
    mean = torch.tensor([[.3, .8], [.1, -.4]], requires_grad=True)
    labels = torch.tensor([[.2, -.1], [-.3, .2]])
    original = Design(torch.tensor([.9, 1.1]), torch.zeros(2), 16., 16.)
    corrected = correction_design(original, [{"coached": True}, {"coached": False}], 4.)
    out = dict(mean=mean, q1=torch.zeros(2), q2=torch.zeros(2))
    difference = data_loss(out, labels, corrected)["actor"] - data_loss(out, labels, original)["actor"]
    gradient, = torch.autograd.grad(difference.sum(), mean)
    torch.testing.assert_close(gradient[0], 4 * (mean[0] - labels[0]) / 16)
    torch.testing.assert_close(gradient[1], torch.zeros(2))
    normal = torch.distributions.Independent(torch.distributions.Normal(
        mean, (16 / corrected.weights).sqrt()[:, None]), 1)
    torch.testing.assert_close(data_loss(out, labels, corrected)["actor"], -normal.log_prob(labels))
    assert not corrected.weights.requires_grad
    assert torch.equal(original.weights, torch.tensor([.9, 1.1]))


@pytest.mark.parametrize("beta", [-1., float("nan"), float("inf")])
def test_invalid_precision_is_rejected(beta):
    with pytest.raises(ValueError, match="precision"):
        correction_design(Design(torch.ones(1), torch.zeros(1), 16., 16.), [{}], beta)


def test_nonboolean_correction_is_rejected():
    with pytest.raises(ValueError, match="boolean"):
        correction_design(Design(torch.ones(1), torch.zeros(1), 16., 16.), [{"coached": 1}], 4.)


def test_fisher_and_predictive_kl_share_corrected_actor_precision(initial):
    agent = Agent("cpu", 123, initial, variant=1)
    learner = agent.learner
    with torch.no_grad():
        for name, p in learner.heads.named_parameters():
            if name.startswith(("q1.", "q2.")):
                p.zero_()
    vector = learner.coordinates.vector()
    feature = torch.linspace(-.5, .5, 96)
    draws = torch.zeros(2, 7)
    unweighted = fisher_factor(learner.coordinates, vector, feature, 1., 16., 16., draws)
    weighted = fisher_factor(learner.coordinates, vector, feature, 5., 16., 16., draws)
    torch.testing.assert_close(weighted[:, :7], unweighted[:, :7] * 5**.5)
    shifted = vector.clone()
    offset = 0
    for name in learner.coordinates.names:
        if name == "actor.ltm.bias":
            shifted[offset] += .01
        offset += learner.coordinates.sizes[name]
    original = Design(torch.ones(1), torch.zeros(1), 16., 16.)
    corrected = correction_design(original, [{"coached": True}], 4.)
    args = (learner.coordinates, vector, shifted, feature[None])
    k0 = joint_kl(*args, original, draws[None])
    k1 = joint_kl(*args, corrected, draws[None])
    torch.testing.assert_close(k1, 5 * k0)


@pytest.mark.parametrize("nonzero_archive", [False, True])
def test_zero_increment_reproduces_original_fit_and_rng(initial, nonzero_archive):
    if nonzero_archive:
        origin = incumbent.create(123, torch.device("cpu"))
        generator = torch.Generator().manual_seed(456)
        origin.archive.update(torch.randn(len(origin.ltm), 4, generator=generator) * .02, alpha=0., beta=1.)
        initial = origin.state_dict()
    old = RepairedIncumbent("cpu", 99, initial, backup="actor_mean")
    new = Agent("cpu", 99, initial, variant=0)
    for i in range(4):
        item = transition(i, coached=i % 2 == 0)
        old.observe(item)
        new.observe(item)
    lhs, rhs = old.learner.state_dict(), new.learner.state_dict()
    rhs.pop("correction_beta")
    assert same(lhs, rhs)
    assert old.acquired == new.acquired == 4
    assert old.fits == new.fits
    assert same(old.learner.last_fit, new.learner.last_fit)
    if nonzero_archive:
        assert new.learner.last_fit["ewc_proposal_difference"] > 0


def test_one_retirement_keeps_flag_without_inflating_counts(initial):
    agent = Agent("cpu", 123, initial, variant=1)
    agent.learner.recipe = replace(agent.learner.recipe, capacity=2)
    seen = []
    agent.learner.retire = lambda record: seen.append(copy.deepcopy(record))
    for i in range(3):
        agent.observe(transition(i, coached=i == 0))
    assert agent.acquired == 3 and len(agent.replay) == 2
    assert len(seen) == 1 and seen[0]["coached"] is True
    _, design, _ = agent.learner.design(seen, generator="fisher")
    assert float(design.weights[0]) >= 4.


def test_resume_preserves_flags_and_rejects_changed_condition(initial):
    a = Agent("cpu", 123, initial, variant=3)
    a.observe(transition(0, coached=True))
    state = copy.deepcopy(a.state_dict())
    b = Agent("cpu", 123, initial, variant=3)
    b.load_state_dict(state)
    assert same(a.state_dict(), b.state_dict())
    with pytest.raises(ValueError, match="condition"):
        Agent("cpu", 123, initial, variant=1).load_state_dict(state)
    del state["replay"][0]["coached"]
    with pytest.raises(ValueError, match="provenance"):
        b.load_state_dict(state)


def test_invalid_provenance_cannot_increment_acquisitions(initial):
    agent = Agent("cpu", 123, initial)
    bad = replace(transition(0, coached=True), latent_source="policy_sample")
    with pytest.raises(ValueError, match="provenance"):
        agent.observe(bad)
    assert agent.acquired == 0 and len(agent.replay) == 0


def test_initialization_is_not_mutated_and_pi_only_changes_recipe(initial):
    before = copy.deepcopy(initial)
    a = Agent("cpu", 123, initial, variant=0)
    b = Agent("cpu", 123, initial, variant=2)
    assert same(initial, before)
    assert torch.equal(a.learner.vector, b.learner.vector)
    assert same(a.learner.archive.state_dict(), b.learner.archive.state_dict())
    assert a.learner.recipe.pi == .025 and b.learner.recipe.pi == .005
