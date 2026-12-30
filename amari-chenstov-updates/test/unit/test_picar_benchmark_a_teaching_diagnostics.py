"""Saved-data-only A probes: provenance integrity, grouping, and immutable output."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_benchmark import (
    a_teaching_diagnostics as diagnostics, foundation, incumbent, phase3_a_actions, storage,
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: pytest.fail("GPU synchronization"))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **kw: pytest.fail("GPU initialization"))
    yield
    torch.set_num_threads(before)


@pytest.fixture
def initial():
    return incumbent.create(123, torch.device("cpu")).state_dict()


def make_source(tmp_path, initial, *, mutate=None, capacity=256, chunks=3, same_layout=False):
    root = tmp_path / "phase3-a-repair-v2"
    root.mkdir()
    all_records, corrections = [], 0
    state = copy.deepcopy(initial)
    state["recipe"]["capacity"] = capacity
    for chunk in range(chunks):
        rows = []
        for episode in range(2):
            trace = []
            sampled_count = 0
            for tick in range(4):
                sampled = not (episode == 0 and tick == 3)
                coached = tick == 1
                frame = SimpleNamespace(controls=torch.tensor([[0., .6]]))
                proposal = (phase3_a_actions.supervisor(frame, foundation.decode([.1 + .02 * chunk, .5]))
                            if coached else phase3_a_actions.propose(frame, torch.linspace(-1., 1., 7),
                                                                      source="policy_sample"))
                trace.append(dict(tick=tick, sampled=sampled, takeover=coached, watched=True,
                                  accepted=True, latent_matched=sampled, latent_source=proposal.source,
                                  issued_residual=proposal.residual.tolist(), executed=proposal.control.tolist(),
                                  capture=f"frame-{tick}", delivered_capture=f"frame-{tick}", sequence=tick))
                if sampled:
                    arrival = len(all_records)
                    g = torch.Generator().manual_seed(800 + arrival)
                    feature = torch.randn(96, generator=g)
                    all_records.append(dict(arrival=arrival, feature=feature, action=proposal.residual.clone(),
                                            next_feature=feature + .01, reward=.1, discount=.9, **{"return": .1}))
                    corrections += int(coached)
                    sampled_count += 1
            rows.append(dict(task="stop" if episode == 0 else "passage", layout=0 if same_layout else chunk,
                             ticks=4, trained=sampled_count, invalid=0, trace=trace))
        acquired = len(all_records)
        state["retired"] = max(0, acquired - capacity)
        snapshot = dict(learner=copy.deepcopy(state), replay=copy.deepcopy(all_records[-capacity:]),
                        acquired=acquired, supervisor_labels=corrections, policy_labels=acquired - corrections,
                        a_repair_schema=1, backup="actor_mean")
        summary = dict(start=chunk * 8, stop=(chunk + 1) * 8, first_episode=chunk * 2, rows=rows,
                       agent=dict(acquired=acquired, supervisor_residual_labels=corrections,
                                  policy_residual_labels=acquired - corrections,
                                  replay=len(snapshot["replay"]), retired=state["retired"]))
        if mutate:
            mutate(chunk, summary, snapshot)
        with storage.unit(root, f"{diagnostics.PREFIX}{chunk * 8:04d}") as pending:
            torch.save(snapshot, pending / "state.pt")
            storage.write(pending / "summary.json", summary)
    return root


def hashes(root):
    return {str(path.relative_to(root)): storage.digest(path) for path in root.rglob("*") if path.is_file()}


def campaign(root):
    return SimpleNamespace(root=root, device=torch.device("cuda"), seed=lambda name: 723 if "split" in name else 724,
                           guard=lambda: None, operation_is=lambda *a, **kw: None)


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_same(a, b)
    else:
        assert left == right


def test_exact_arrival_join_deduplicates_overlaps_and_does_not_count_ticks(tmp_path, initial):
    root = make_source(tmp_path, initial)
    before = hashes(root)
    rows, _, provenance = diagnostics.load_saved(root)
    assert provenance["ticks"] == 24
    assert provenance["accepted"] == provenance["unique_records"] == len(rows) == 21
    assert provenance["corrections"] == 6
    assert provenance["duplicate_replay_records"] == 21
    assert [row["arrival"] for row in rows] == list(range(21))
    assert rows[3]["episode"] == 1 and rows[3]["tick"] == 0
    assert all(row["coached"] == (row["tick"] == 1) for row in rows)
    assert all(row["scene"] == [row["task"], row["layout"]] for row in rows)
    assert hashes(root) == before


@pytest.mark.parametrize("tamper", ["residual", "counts", "source", "receipt", "episode_count", "duplicate", "arrival"])
def test_unverifiable_provenance_fails_clearly(tmp_path, initial, tamper):
    def mutate(chunk, summary, state):
        if chunk != 1:
            return
        if tamper == "residual":
            state["replay"][-1]["action"][0] += 1e-6
        elif tamper == "counts":
            state["supervisor_labels"] += 1
        elif tamper == "source":
            summary["rows"][0]["trace"][1]["latent_source"] = "policy_sample"
        elif tamper == "receipt":
            summary["rows"][0]["trace"][1]["accepted"] = False
        elif tamper == "episode_count":
            summary["rows"][0]["trained"] -= 1
        elif tamper == "duplicate":
            state["replay"][0]["feature"][0] += 1
        elif tamper == "arrival":
            state["replay"][-1]["arrival"] = 0

    root = make_source(tmp_path, initial, mutate=mutate)
    with pytest.raises(ValueError, match="A teaching diagnostics:"):
        diagnostics.load_saved(root)


def test_missing_saved_feature_coverage_is_not_fabricated(tmp_path, initial):
    root = make_source(tmp_path, initial, capacity=2)
    with pytest.raises(ValueError, match="do not cover every accepted arrival"):
        diagnostics.load_saved(root)


def test_only_sealed_teaching_units_are_read_never_screening(tmp_path, initial, monkeypatch):
    root = make_source(tmp_path, initial)
    screen = root / "units/p3-screen-00-A-v1-teach-0000"
    screen.mkdir()
    (screen / "state.pt").touch()
    (screen / "summary.json").touch()
    observed = []
    original = torch.load

    def load(path, **kwargs):
        observed.append(Path(path))
        assert Path(path).parent.name.startswith(diagnostics.PREFIX)
        return original(path, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    diagnostics.load_saved(root)
    assert len(observed) == 3
    with pytest.raises(ValueError, match="only tune-00"):
        diagnostics._receipt(root, screen)


def test_unsealed_chunk_and_wrong_source_root_are_rejected(tmp_path, initial):
    root = make_source(tmp_path, initial)
    folder = root / "units" / (diagnostics.PREFIX + "0024")
    folder.mkdir()
    with pytest.raises(ValueError, match="unsealed"):
        diagnostics.load_saved(root)
    with pytest.raises(ValueError, match="development source"):
        diagnostics.load_saved(tmp_path / "phase3-screen")


def test_group_split_has_no_layout_or_episode_overlap_and_is_reproducible():
    rows = [dict(layout=layout, episode=layout * 10 + episode)
            for layout in range(5) for episode in range(3) for _ in range(2)]
    split = diagnostics.group_split(rows, 17)
    assert split == diagnostics.group_split(rows, 17)
    train, held, train_groups, held_groups = split
    assert train and held and set(train_groups).isdisjoint(held_groups)
    assert {rows[i]["layout"] for i in train}.isdisjoint(rows[i]["layout"] for i in held)
    assert {rows[i]["episode"] for i in train}.isdisjoint(rows[i]["episode"] for i in held)
    assert sorted(train + held) == list(range(len(rows)))


def test_same_layout_warns_and_does_not_leak_by_splitting_ticks(tmp_path, initial):
    root = make_source(tmp_path, initial, same_layout=True)
    result = diagnostics.run(campaign(tmp_path / "output"), initial, root)
    assert result["correction_fit"]["status"] == "inconclusive"
    assert result["correction_fit"]["heldout_arrivals"] == []
    assert result["correction_fit"]["latent_error"] is None
    assert result["warnings"] and result["status"] == "completed"
    assert result["fit_exposures"] == 0


def test_cpu_run_is_immutable_resumable_and_reports_scalar_motor_errors(tmp_path, initial, monkeypatch):
    root = make_source(tmp_path, initial)
    output = tmp_path / "output"
    before, initial_before = hashes(root), copy.deepcopy(initial)
    c = campaign(output)
    result = diagnostics.run(c, initial, root)
    assert result["device"] == "cpu" and result["requested_device"] == "cuda"
    assert result["new_observations"] == result["new_teacher_attention_s"] == result["rollout_calls"] == 0
    assert result["provenance"]["unique_records"] == 21
    assert result["fit_exposures"] == len(result["correction_fit"]["train_arrivals"])
    assert result["fit_exposures"] < result["provenance"]["corrections"]
    assert result["source_fingerprint_sha256"] and result["initial_head_sha256"]
    for key in ("message", "status", "correction_preferred_fraction", "mean_advantage"):
        assert key in result["ranking"]
    fit = result["correction_fit"]
    assert set(fit["train_layouts"]).isdisjoint(fit["heldout_layouts"])
    assert fit["message"] and fit["latent_error"] >= 0 and fit["heldout_motor_error"] >= 0
    assert "physical_control_mse" not in fit["heldout"]["after"]
    assert fit["heldout"]["after"]["steering_mse_rad2"] >= 0
    rows, _, _ = diagnostics.load_saved(root)
    expected_motor_mse = torch.stack([
        (torch.tensor([0., .6]) - rows[i]["executed"]).square()
        for i in fit["train_arrivals"]]).mean()
    assert fit["motor_error_before"] == pytest.approx(float(expected_motor_mse), abs=1e-5)
    assert result["hypotheses"]["retention"]["status"] == "untested"
    assert storage.sealed(output, diagnostics.KEY, verify=True) == result
    assert hashes(root) == before
    assert_same(initial, initial_before)
    output_before = hashes(output)
    monkeypatch.setattr(diagnostics, "correction_fit", lambda *a, **kw: pytest.fail("resume refit"))
    assert diagnostics.run(c, initial, root) == result
    assert hashes(output) == output_before and hashes(root) == before


def test_output_cannot_be_inside_source(tmp_path, initial):
    source = make_source(tmp_path, initial)
    with pytest.raises(ValueError, match="separate output root"):
        diagnostics.run(campaign(source / "new-output"), initial, source)


def test_completed_output_rejects_changed_initial_identity_without_mutation(tmp_path, initial):
    source = make_source(tmp_path, initial)
    c = campaign(tmp_path / "output")
    diagnostics.run(c, initial, source)
    before = hashes(c.root)
    altered = copy.deepcopy(initial)
    altered["target"][0] += .5
    with pytest.raises(ValueError, match="identity differs"):
        diagnostics.run(c, altered, source)
    assert hashes(c.root) == before


def test_unverified_motor_reconstruction_warns_but_retains_latent_fit(tmp_path, initial, monkeypatch):
    source = make_source(tmp_path, initial)
    rows, _, _ = diagnostics.load_saved(source)
    monkeypatch.setattr(diagnostics, "reconstruct_base", lambda row: (None, .1))
    result, fitted, warnings = diagnostics.correction_fit(diagnostics.SavedHead(initial), rows, 27)
    assert fitted is not None and result["latent_error"] >= 0
    assert result["heldout_motor_error"] is None
    assert any("motor-error metrics omitted" in warning for warning in warnings)


def test_ranking_uses_target_twin_minimum_and_existing_sampled_awac_baseline():
    class Head:
        target = torch.tensor([2.])
        recipe = dict(action_variance=4., temperature=2., log_weight_bound=5.)

        def predict(self, vector, features, actions):
            assert vector is self.target
            return dict(mean=torch.ones_like(actions), q1=actions[..., 0], q2=actions[..., 0] + 2.)

    rows = [dict(feature=torch.zeros(96), action=torch.full((7,), 3.), coached=True),
            dict(feature=torch.zeros(96), action=torch.zeros(7), coached=False)]
    draws = torch.ones(2, 4, 7)
    result, delta, weights = diagnostics.ranking(Head(), rows, draws)
    torch.testing.assert_close(delta, torch.tensor([2., -1.]))
    torch.testing.assert_close(weights, torch.tensor([1., torch.exp(torch.tensor(-1.5))]))
    assert result["corrections"]["positive_q_fraction"] == 1.
    assert result["correction_precision_share"] == pytest.approx(float(weights[0] / weights.sum()))
    assert result["correction_precision_share_beta4"] == pytest.approx(float((weights[0] + 4) / (weights.sum() + 4)))
