"""Plan 24 A action provenance and target-only repair, without rollouts."""

import copy
import io
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_benchmark import foundation, incumbent, phase3_a_actions as actions
from numerical_experiment.picar_benchmark.phase3_a_learner import Learner, RepairedIncumbent, mean_target
from numerical_experiment.picar_benchmark.phase3_types import Frame, Transition, pack, unpack


@pytest.fixture(autouse=True)
def single_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def initial_state():
    return incumbent.create(123, torch.device("cpu")).state_dict()


def frame(t=0.):
    features = torch.linspace(-1., 1., 192).reshape(2, 96) + t / 10.
    return Frame("stop", features, torch.tensor([[.10, .65], [0., 0.]]), .12, None, t)


def transition(t=0, *, coached=False):
    obs = frame(t)
    if coached:
        proposal = actions.supervisor(obs, foundation.decode([-.25, .55]))
    else:
        residual = torch.linspace(-.8, 1.2, 7) + t / 20.
        proposal = actions.propose(obs, residual, source="policy_sample")
    latent = actions.admitted_residual(obs, proposal, proposal.control)
    return Transition(obs, proposal.control, frame(t + 1), .1 + t / 10., .9, coached,
                      latent=latent, latent_source=proposal.source)


def records():
    return [dict(feature=frame(i).features[0], action=torch.linspace(-.4, .6, 7),
                 next_feature=frame(i + 1).features[0], reward=.2 + i, discount=.9 if i < 2 else 0.,
                 **{"return": 3. - i}, arrival=i) for i in range(3)]


def learner(initial_state, backup):
    base = incumbent.create(123, torch.device("cpu"))
    model = Learner(base.heads, base.recipe, 123, base.method, backup=backup)
    model.load_state_dict(initial_state)
    return model


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.device == right.device
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        for a, b in zip(left, right, strict=True):
            same_state(a, b)
    else:
        assert left == right


def test_sampled_residual_survives_many_to_one_canonical_aliasing_exactly():
    obs = frame()
    sampled = torch.tensor([-.8, .4, .3, -.4, 1.2, -1.1, .9], dtype=torch.float64,
                           requires_grad=True)
    proposal = actions.propose(obs, sampled, source="policy_sample")
    expected = sampled.detach().float().clone()
    command = foundation.decode(proposal.control.tolist())
    base = foundation.decode(obs.controls[0].tolist())
    canonical = incumbent.logits(command, torch.device("cpu")) - incumbent.logits(base, torch.device("cpu"))
    alias = actions.propose(obs, canonical, source="policy_sample")
    torch.testing.assert_close(alias.control, proposal.control, rtol=0., atol=2e-6)
    assert not torch.allclose(canonical, expected)
    with torch.no_grad():
        sampled.add_(10.)
    assert isinstance(proposal, actions.Proposal)
    assert proposal.source == "policy_sample"
    assert proposal.residual.dtype == torch.float32 and proposal.residual.device.type == "cpu"
    assert not proposal.residual.requires_grad
    assert torch.equal(proposal.residual, expected)
    label = actions.admitted_residual(obs, proposal, proposal.control.clone())
    assert torch.equal(label, expected)
    assert label.data_ptr() != proposal.residual.data_ptr()
    label.zero_()
    assert torch.equal(proposal.residual, expected)


def test_supervisor_constructs_its_own_explicit_premap_label(initial_state):
    obs = frame()
    rejected = actions.propose(obs, torch.full((7,), 2.), source="policy_sample")
    command = foundation.decode([-.25, .55])
    proposal = actions.supervisor(obs, command)
    expected = incumbent.logits(command, torch.device("cpu")) - incumbent.logits(
        foundation.decode(obs.controls[0].tolist()), torch.device("cpu"))
    assert proposal.source == "supervisor"
    assert torch.equal(proposal.residual, expected)
    assert not torch.equal(proposal.residual, rejected.residual)
    torch.testing.assert_close(proposal.control, torch.from_numpy(foundation.encode(command)), rtol=0., atol=2e-6)
    label = actions.admitted_residual(obs, proposal, proposal.control)
    model = RepairedIncumbent("cpu", 123, initial_state, backup="sampled")
    model.observe(Transition(obs, proposal.control, frame(1), .2, .9, True,
                             latent=label, latent_source=proposal.source))
    assert torch.equal(model.replay[0]["action"], expected)
    assert model.stats()["supervisor_residual_labels"] == 1
    assert model.stats()["policy_residual_labels"] == 0


def test_absent_execution_never_admits_a_residual():
    obs = frame()
    proposal = actions.propose(obs, torch.ones(7), source="policy_sample")
    assert actions.admitted_residual(obs, proposal, None) is None


@pytest.mark.parametrize("tamper", ["execution", "proposal_control", "residual"])
def test_changed_execution_or_action_chart_is_rejected(tamper):
    obs = frame()
    proposal = actions.propose(obs, torch.linspace(-1., 1., 7), source="policy_sample")
    executed = proposal.control.clone()
    if tamper == "execution":
        executed[1] += .1
    elif tamper == "proposal_control":
        proposal = replace(proposal, control=proposal.control + torch.tensor([0., .1]))
    else:
        proposal = replace(proposal, residual=proposal.residual + 2.)
    with pytest.raises(ValueError, match="Executed control differs"):
        actions.admitted_residual(obs, proposal, executed)


@pytest.mark.parametrize("residual", [
    torch.tensor(0.), torch.zeros(6), torch.zeros(8), torch.zeros(1, 7),
    torch.tensor([float("nan"), 0., 0., 0., 0., 0., 0.]),
    torch.tensor([0., 0., 0., float("inf"), 0., 0., 0.]),
    torch.tensor([0., 0., 0., 0., 0., 0., -float("inf")]),
], ids=["scalar", "short", "long", "batch", "nan", "infinity", "negative-infinity"])
def test_invalid_residual_vectors_are_rejected(residual):
    with pytest.raises(ValueError, match="finite seven-dimensional vector"):
        actions.propose(frame(), residual, source="policy_sample")


@pytest.mark.parametrize("source", [None, "", "canonical", "actor"])
def test_unknown_residual_sources_are_rejected(source):
    with pytest.raises(ValueError, match="provenance"):
        actions.propose(frame(), torch.zeros(7), source=source)


@pytest.mark.parametrize("source", [None, "policy_sample", "supervisor"])
def test_transition_roundtrip_preserves_optional_latent_provenance(source):
    item = replace(transition(coached=source == "supervisor"), latent_source=source)
    buffer = io.BytesIO()
    torch.save(pack(item), buffer)
    buffer.seek(0)
    restored = unpack(torch.load(buffer, map_location="cpu", weights_only=True))
    same_state(pack(item), pack(restored))
    assert restored.latent_source == source
    if source is None:
        legacy = pack(item)
        del legacy["latent_source"]
        assert unpack(legacy).latent_source is None
        assert Transition(item.obs, item.action, item.next_obs, .1, .9, False).latent_source is None


def test_mean_target_follows_nonzero_actor_mean_twin_minimum_and_terminal_mask():
    target = torch.tensor([1.], requires_grad=True)
    next_features = torch.tensor([[2., 1.], [-3., -2.], [4., 3.]])

    class Coordinates:
        def __init__(self):
            self.calls = []

        def predict(self, params, features, action):
            assert params is target and features is next_features
            self.calls.append(action.clone())
            return {"mean": params[0] * features[:, :1].expand(-1, 7),
                    "q1": 3. * action[:, 0] + 2., "q2": -action[:, 0] + 5.}

    coordinates = Coordinates()
    model = SimpleNamespace(coordinates=coordinates, target=target, vector=torch.tensor([99.]))
    data = dict(action=torch.full((3, 7), 9.), feature=next_features - 10.,
                next_feature=next_features, reward=torch.tensor([1., -2., 7.]),
                discount=torch.tensor([.5, .25, 0.]))
    result = mean_target(model, data)
    assert len(coordinates.calls) == 2
    assert torch.equal(coordinates.calls[0], torch.zeros(3, 7))
    assert torch.equal(coordinates.calls[1], next_features[:, :1].expand(-1, 7))
    assert torch.equal(result, torch.tensor([2.5, -3.75, 7.]))
    assert not result.requires_grad


@pytest.mark.parametrize("generator", ["targets", "fisher"])
def test_mean_backup_changes_only_targets_with_paired_weights_and_draws(initial_state, monkeypatch, generator):
    sampled, changed = (learner(initial_state, backup) for backup in ("sampled", "actor_mean"))
    for model in (sampled, changed):
        with torch.no_grad():
            model.coordinates.parameters(model.target)["actor.ltm.bias"].copy_(torch.linspace(-.6, .8, 7))
        monkeypatch.setattr(model, "choose", lambda *a, **kw: pytest.fail("design sampled a new observation/action"))
    before = sampled.state_dict()
    same_state(before, changed.state_dict())
    rows = records()
    original_rows = copy.deepcopy(rows)
    sampled_data, sampled_design, sampled_diagnostic = sampled.design(rows, generator=generator)
    data, design, diagnostic = changed.design(rows, generator=generator)
    same_state(data, sampled_data)
    same_state(rows, original_rows)
    assert torch.equal(design.weights, sampled_design.weights)
    assert design.action_variance == sampled_design.action_variance
    assert design.critic_variance == sampled_design.critic_variance
    assert torch.equal(design.targets, mean_target(changed, data))
    assert not torch.equal(design.targets, sampled_design.targets)
    assert design.targets[-1] == data["reward"][-1]
    assert not design.targets.requires_grad and not design.weights.requires_grad
    for key in sampled_diagnostic.keys() - {"target_min", "target_max"}:
        assert diagnostic[key] == sampled_diagnostic[key]
    assert diagnostic["target_min"] == float(design.targets.min())
    assert diagnostic["target_max"] == float(design.targets.max())
    expected_rng = torch.Generator().set_state(before["rng"][generator])
    torch.randn((len(rows), changed.recipe.integration_draws, 7), generator=expected_rng)
    after = changed.state_dict()
    same_state(sampled.state_dict(), after)
    for key in before.keys() - {"rng"}:
        same_state(before[key], after[key])
    for name, state in before["rng"].items():
        expected = expected_rng.get_state() if name == generator else state
        assert torch.equal(after["rng"][name], expected)
    assert not torch.equal(before["rng"][generator], after["rng"][generator])


def test_initial_zero_actor_mean_recovers_deterministic_zero_backup(initial_state):
    model = RepairedIncumbent("cpu", 123, initial_state, backup="actor_mean")
    proposal = model.propose(frame(), explore=False)
    assert proposal.source == "policy_mean" and torch.equal(proposal.residual, torch.zeros(7))
    assert torch.equal(proposal.control, frame().controls[0])
    data, design, _ = model.learner.design(records())
    out = model.learner.coordinates.predict(model.learner.target, data["next_feature"],
                                            torch.zeros_like(data["action"]))
    assert torch.equal(out["mean"], torch.zeros_like(data["action"]))
    zero_target = data["reward"] + data["discount"] * torch.minimum(out["q1"], out["q2"])
    assert torch.equal(design.targets, zero_target)
    assert model.stats()["acquired"] == model.stats()["fits"] == model.stats()["retired"] == 0


@pytest.mark.parametrize("coached, source", [
    (False, None), (False, "supervisor"), (False, "policy_mean"),
    (True, None), (True, "policy_sample"), (True, "policy_mean"),
])
def test_observe_rejects_missing_or_wrong_provenance_without_advancing(initial_state, coached, source):
    model = RepairedIncumbent("cpu", 123, initial_state, backup="sampled")
    before = model.state_dict()
    with pytest.raises(ValueError, match="residual provenance"):
        model.observe(replace(transition(coached=coached), latent_source=source))
    same_state(before, model.state_dict())


def test_unknown_backup_is_rejected(initial_state):
    with pytest.raises(ValueError, match="Unknown A repair backup"):
        learner(initial_state, "zero")


@pytest.mark.parametrize("backup, cadence", [("actor_mean", 4), ("sampled", 1)])
def test_checkpoint_rejects_incompatible_backup_or_cadence(initial_state, backup, cadence):
    original = RepairedIncumbent("cpu", 123, initial_state, backup="sampled")
    restored = RepairedIncumbent("cpu", 123, initial_state, backup=backup, update_every=cadence)
    before = restored.state_dict()
    with pytest.raises(ValueError, match="action/backup/cadence contract differs"):
        restored.load_state_dict(original.state_dict())
    same_state(before, restored.state_dict())


@pytest.mark.parametrize("backup", ["sampled", "actor_mean"])
def test_four_observation_cadence_and_exact_resume_include_rng_and_counters(initial_state, monkeypatch, backup):
    original = RepairedIncumbent("cpu", 123, initial_state, backup=backup)
    monkeypatch.setattr(original.learner, "retire", lambda *a: pytest.fail("tiny repair test retired an observation"))
    assert original.learner.archive.rank == 64 and original.learner.archive.factor.shape[1] == 0
    for i in range(4):
        original.observe(transition(i, coached=i == 1))
        assert original.fits == (original.learner.recipe.rounds if i == 3 else 0)
    stats = original.stats()
    assert stats["cadence"] == 4 and stats["backup"] == backup
    assert stats["policy_residual_labels"] == 3 and stats["supervisor_residual_labels"] == 1
    assert stats["provenance_ok"] and stats["last_fit"] is not None
    original.propose(frame(4), explore=True)
    original.learner.design(list(original.replay), generator="fisher")
    for name, generator in original.learner.generators.items():
        assert not torch.equal(generator.get_state(), initial_state["rng"][name])
    checkpoint = io.BytesIO()
    torch.save(original.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = RepairedIncumbent("cpu", 123, initial_state, backup=backup)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    monkeypatch.setattr(restored.learner, "retire", lambda *a: pytest.fail("tiny repair test retired an observation"))
    same_state(original.state_dict(), restored.state_dict())
    assert original.stats() == restored.stats()
    rng_before = original.learner.generators["exploration"].get_state()
    for explore in (False, True, True):
        left, right = (model.propose(frame(4), explore=explore) for model in (original, restored))
        assert left.source == right.source == ("policy_sample" if explore else "policy_mean")
        assert torch.equal(left.residual, right.residual) and torch.equal(left.control, right.control)
    assert not torch.equal(rng_before, original.learner.generators["exploration"].get_state())
    for model in (original, restored):
        before = copy.deepcopy(model.state_dict())
        model.learner.design(list(model.replay))
        after = model.state_dict()
        for key in before.keys() - {"learner"}:
            same_state(before[key], after[key])
        for key in before["learner"].keys() - {"rng"}:
            same_state(before["learner"][key], after["learner"][key])
    same_state(original.state_dict(), restored.state_dict())
    for i in range(4, 8):
        item = transition(i, coached=i == 6)
        for model in (original, restored):
            model.observe(item)
            assert model.fits == model.learner.recipe.rounds * (2 if i == 7 else 1)
        same_state(original.state_dict(), restored.state_dict())
        assert original.stats() == restored.stats()
    assert original.acquired == 8 and len(original.replay) == 8 and original.learner.retired == 0
    assert original.learner.version == original.fits
    assert original.learner.evaluations == original.fits * original.learner.recipe.steps
    assert original.stats()["policy_residual_labels"] == 6
    assert original.stats()["supervisor_residual_labels"] == 2
