"""CPU math, scoped instrumentation, and immutable supplementary-artifact tests."""

import copy
from dataclasses import asdict
import json

import pytest
import torch
from torch import nn

from mnist_experiment.fisher_memory import artifacts
from mnist_experiment.fisher_memory.learner import FitSettings, StopRequested
from mnist_experiment.fisher_memory_stm_capacity import core, model
from mnist_experiment.variance_governor import audit, numerics
from mnist_experiment.variance_governor.config import component_seed, configuration, recipe
from mnist_experiment import variance_governor_diagnostics as diagnostics
from src.parameters import ParameterLayout


@pytest.fixture(scope="module", autouse=True)
def cpu_settings():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


def identity_metric():
    jn = torch.zeros((1, 54, 2), dtype=torch.float64)
    jn[0, :2] = 2*torch.eye(2, dtype=torch.float64)
    return jn, jn[:0]


def test_equal_mean_norms_hide_a_nonzero_vector_gap_and_mc_floor():
    jn, jr = identity_metric()
    actual = torch.tensor([[1., 0.], [3., 0.]], dtype=torch.float64)
    proxy = torch.tensor([[0., 1.], [0., 3.]], dtype=torch.float64)
    result = diagnostics.mean_comparison(actual, proxy, jn, jr)
    assert result["actual_mean_squared_motion"] == result["surrogate_mean_squared_motion"] == 4.
    assert result["squared_vector_mean_gap"] == 8.
    assert result["actual_variance"] == result["surrogate_variance"] == 2.
    assert result["independent_mean_sampling_floor"] == 2.
    assert result["gap_minus_estimated_sampling_floor"] == 6.
    assert result["Qa"] == result["Qf"] == 2


def test_common_shift_preserves_vector_gap_and_centered_variability():
    jn, jr = identity_metric()
    actual = torch.tensor([[1., 0.], [3., 0.]], dtype=torch.float64)
    proxy = torch.tensor([[0., 1.], [0., 3.]], dtype=torch.float64)
    shift = torch.tensor([2.**30, -2.**30], dtype=torch.float64)
    first = diagnostics.mean_comparison(actual, proxy, jn, jr)
    shifted = diagnostics.mean_comparison(actual+shift, proxy+shift, jn, jr)
    for key in ("squared_vector_mean_gap", "actual_variance", "surrogate_variance",
                "independent_mean_sampling_floor"):
        assert first[key] == shifted[key]


def quadratic(parameter):
    target = parameter.new_tensor([1., 2.])
    value = .5*(parameter-target).square().sum()
    return value, {"quadratic": value}


def test_inactive_gradient_residual_is_distinct_from_projected_stationarity():
    accepted = torch.tensor([1., 0.], dtype=torch.float64)
    result = diagnostics.accepted_diagnostics(quadratic, accepted, torch.zeros_like(accepted),
                                              torch.tensor([0]), torch.tensor([0]))
    assert result["projected_gradient_inf_norm"] == 0.
    assert result["full_gradient_inf_norm"] == result["inactive_gradient_inf_norm"] == 2.
    assert result["ltm_update"] == dict(norm=1., rms=1., moved_coordinates=1)
    assert result["stm_update"] == dict(norm=0., rms=0., moved_coordinates=0)


def test_dense_residual_uses_contracted_state_not_full_fit_optimum():
    start = torch.zeros(2, dtype=torch.float64)
    full = torch.tensor([1., 2.], dtype=torch.float64)
    contracted = start + .5*(full-start)
    full_result = diagnostics.accepted_diagnostics(quadratic, full, start,
                                                  torch.arange(2), torch.tensor([0]))
    final = diagnostics.accepted_diagnostics(quadratic, contracted, start,
                                             torch.arange(2), torch.tensor([0]))
    assert full_result["full_gradient_inf_norm"] == 0.
    assert final["full_gradient_inf_norm"] == final["projected_gradient_inf_norm"] == 1.
    assert final["accepted_objective"] == .625


class TinyModel(nn.Module):
    output_dim = 54

    def __init__(self):
        super().__init__()
        self.ltm = nn.Parameter(torch.tensor([.3], dtype=torch.float64))
        self.stm = nn.Parameter(torch.tensor([.4], dtype=torch.float64))


def tiny_prediction(net, layout, theta, x):
    signal = x[:, 0, 0, 0]
    first = theta[0]*(1+theta[1]**2)*signal
    second = theta[0]+theta[1]*signal
    return torch.cat((torch.stack((first, second), dim=1), first[:, None].expand(-1, 52)*0), dim=1)


@pytest.fixture
def tiny_snapshot(monkeypatch):
    def build(*args, **kwargs):
        net = TinyModel().to(device=kwargs.get("device", "cpu"), dtype=kwargs.get("dtype", torch.float64))
        return net, ParameterLayout.from_module(net)
    monkeypatch.setattr(model, "build_model", build)
    monkeypatch.setattr(model, "memory_indices", lambda layout: (torch.tensor([0]), torch.tensor([1])))
    monkeypatch.setattr(model, "flat_prediction", tiny_prediction)
    monkeypatch.setattr(numerics, "flat_prediction", tiny_prediction)
    net, layout = build()
    x = torch.zeros((2, 2, 84, 84), dtype=torch.float64)
    x[:, 0, 0, 0] = torch.tensor([1., -.7])
    cfg = FitSettings(pi=.5, ridge_ratio=.3, lambda_f=1.5, num_probes=2,
                      fd_step=.01, max_iter=4, max_eval=12, chunk_size=1)
    return dict(theta=layout.flatten_module(net, detach=True), new_x=x[:1],
        new_y=torch.ones((1, 54), dtype=torch.float64), replay_x=x[1:],
        replay_y=torch.full((1, 54), -.2, dtype=torch.float64), ages=torch.tensor([.25]),
        fisher=torch.tensor([[.7]], dtype=torch.float64), anchor=torch.tensor([.2], dtype=torch.float64),
        seed=25, settings=asdict(cfg), layout=layout.metadata(), selection_draws=4,
        forecast_backend="correlated", n=1, step=0)


def test_scoped_audit_captures_actual_dense_post_contraction_states(tiny_snapshot, monkeypatch):
    raw = []
    original = audit.reduced_solve
    def solve(start, objective, cfg, indices, check_stop=None):
        accepted, result = original(start, objective, cfg, indices, check_stop)
        raw.append((start.clone(), objective, accepted.clone(), indices.clone()))
        return accepted, result
    monkeypatch.setattr(audit, "reduced_solve", solve)
    snapshot = dict(tiny_snapshot, policy="Dense")
    saved = copy.deepcopy(snapshot)
    before = torch.random.get_rng_state().clone()
    result = diagnostics.supplement_snapshot(snapshot, draws=3, forecast_draws=8, ceiling=1e-6)
    assert len(raw) == len(result["accepted_state_diagnostics"]) == 3
    assert result["surrogate_alpha"] < 1.
    assert not any(fit["dense_fallbacks"] for fit in result["variance_audit"]["fits"])
    with core.bindings():
        for (start, objective, full, indices), branch in zip(raw, result["accepted_state_diagnostics"]):
            expected = start + result["surrogate_alpha"]*(full-start)
            expected_result = diagnostics.accepted_diagnostics(objective, expected, start, indices, torch.tensor([0]))
            assert branch == expected_result
    assert result["mean_response"]["Qa"] == 3 and result["mean_response"]["Qf"] == 8
    assert result["mean_response"]["actual_variance"] == pytest.approx(result["variance_audit"]["actual_variance"])
    assert torch.equal(before, torch.random.get_rng_state())
    assert audit.reduced_solve is solve
    for key, value in snapshot.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, saved[key], rtol=0, atol=0)
        else:
            assert value == saved[key]
    json.dumps(result, allow_nan=False)


def test_audit_hooks_restore_on_cancellation(tiny_snapshot):
    functions = (audit.forecast, audit.response_from_measurement, audit.reduced_solve,
                 audit._motion_summary, model.flat_prediction)
    calls = 0
    def stop():
        nonlocal calls
        calls += 1
        return calls == 12
    with pytest.raises(StopRequested):
        diagnostics.supplement_snapshot(tiny_snapshot, draws=2, forecast_draws=4, check=stop)
    assert functions == (audit.forecast, audit.response_from_measurement, audit.reduced_solve,
                         audit._motion_summary, model.flat_prediction)


@pytest.fixture
def saved_source(tmp_path, tiny_snapshot):
    root = tmp_path/"source"
    cfg = configuration(smoke=True, device="cpu")
    parent = "B--trajectory-development--grid-0000-test"
    snapshots = [dict(tiny_snapshot, n=n, step=index, seed=25+index,
                      recipe=recipe(cfg, "B").mapping()) for index, n in enumerate((1, 50, 100))]
    with artifacts.Store(root, {"protocol": "source-test"}) as store:
        store.write_json(None, "resolved_config.json", cfg.mapping())
        store.begin(parent, {"kind": "grid_registration_trajectory"})
        store.save_checkpoint(parent, dict(snapshots=snapshots))
        store.complete(parent)
        for index, name in enumerate(("audit-0", "audit-1", "audit-2", "audit-dense")):
            snapshot = snapshots[min(index, 2)]
            seeds = {name: component_seed(snapshot["seed"], "audit_"+name) for name in
                     ("selection", "forecast", "complete_fits", "correlated")}
            seeds["objective"] = snapshot["seed"]
            unit = "decision-"+name
            store.begin(unit, {"kind": "source_audit"})
            store.write_json(unit, "result.json", dict(n=snapshot["n"], step=snapshot["step"],
                selected_cap=2, policy="Dense" if index == 3 else "D", forecast_backend="correlated",
                safety=1., ceiling=1e6, seeds=seeds, selection_draws=4, draws=2, forecast_draws=4))
            store.complete(unit)
    return root, cfg


def tree_hashes(root):
    return {str(path.relative_to(root)): diagnostics.file_digest(path)
            for path in root.rglob("*") if path.is_file()}


def test_completed_diagnostics_resume_without_source_mutation(saved_source, tmp_path, monkeypatch):
    source, cfg = saved_source
    source_hashes = tree_hashes(source)
    scientific_sources = diagnostics.sources()
    assert "mnist_experiment/variance_governor_diagnostics.py" not in scientific_sources
    plan = diagnostics.source_plan(source)
    destination = tmp_path/"diagnostics"
    identity = {"protocol": diagnostics.PROTOCOL, "allocation_family": "plan20"}
    with artifacts.Store(destination, identity) as store:
        results = diagnostics.run_cases(store, plan, cfg, device="cpu", draws=2, forecast_draws=4)
        assert len(results) == 4
        assert all(result["source"]["source_unit_seal"] == plan["source_unit_seal"] for result in results)
    completed_hashes = tree_hashes(destination/"units")
    monkeypatch.setattr(diagnostics, "supplement_snapshot", lambda *args, **kwargs: pytest.fail("completed audit reran"))
    with artifacts.Store(destination, identity, resume=True) as store:
        assert len(diagnostics.run_cases(store, plan, cfg, device="cpu", draws=2, forecast_draws=4)) == 4
        with pytest.raises(artifacts.ImmutableError):
            store.write_json("audit-0", "result.json", {})
    assert tree_hashes(destination/"units") == completed_hashes
    assert tree_hashes(source) == source_hashes
    assert diagnostics.sources() == scientific_sources


def test_interrupted_case_resumes_without_rewriting_completed_audit(saved_source, tmp_path, monkeypatch):
    source, cfg = saved_source
    plan = diagnostics.source_plan(source)
    destination = tmp_path/"interrupted"
    identity = {"protocol": diagnostics.PROTOCOL}
    calls = []
    def fake(snapshot, **kwargs):
        calls.append(snapshot["n"])
        if len(calls) == 2:
            raise StopRequested("test interruption")
        seeds = {name: component_seed(snapshot["seed"], "audit_"+name) for name in
                 ("selection", "forecast", "complete_fits", "correlated")}
        seeds["objective"] = snapshot["objective_seed"]
        return dict(variance_audit=dict(selected_cap=2, seeds=seeds))
    monkeypatch.setattr(diagnostics, "supplement_snapshot", fake)
    with artifacts.Store(destination, identity) as store:
        with pytest.raises(StopRequested):
            diagnostics.run_cases(store, plan, cfg, device="cpu", draws=2, forecast_draws=4)
        assert store.is_complete("audit-0") and not store.is_complete("audit-1")
    first_hashes = tree_hashes(destination/"units"/"audit-0")
    with artifacts.Store(destination, identity, resume=True) as store:
        assert len(diagnostics.run_cases(store, plan, cfg, device="cpu", draws=2, forecast_draws=4)) == 4
    assert calls == [1, 50, 50, 100, 100]
    assert tree_hashes(destination/"units"/"audit-0") == first_hashes


def test_main_rejects_unbound_source_configuration_before_creating_output(saved_source, tmp_path, monkeypatch):
    source, _ = saved_source
    destination = tmp_path/"rejected"
    monkeypatch.setattr(diagnostics, "FAMILY", tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        diagnostics.main(["--source-root", str(source), "--root", str(destination), "--device", "cpu"])
    assert not destination.exists()


def test_clear_stop_requires_resume_before_loading_source(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "source_plan", lambda root: pytest.fail("source loaded before argument rejection"))
    with pytest.raises(SystemExit) as error:
        diagnostics.main(["--clear-stop", "--device", "cpu"])
    assert error.value.code == 2


@pytest.mark.parametrize("status,marker,allowed", [
    (None, False, False), ("running", False, False), ("running", True, False),
    ("completed", False, False), ("completed", True, True),
])
def test_gpu_main_requires_both_source_completion_signals(tmp_path, monkeypatch, status, marker, allowed):
    source, destination = tmp_path/"source", tmp_path/"diagnostics"
    source.mkdir()
    if status is not None:
        (source/"status.json").write_text(json.dumps(dict(status=status)))
    if marker:
        (source/"study_completed.json").write_text("{}")
    monkeypatch.setattr(diagnostics, "FAMILY", tmp_path)
    def reached_source(root):
        raise RuntimeError("passed GPU completion guard")
    monkeypatch.setattr(diagnostics, "source_plan", reached_source)
    arguments = ["--source-root", str(source), "--root", str(destination), "--device", "cuda"]
    if allowed:
        with pytest.raises(RuntimeError, match="passed GPU completion guard"):
            diagnostics.main(arguments)
    else:
        with pytest.raises(SystemExit) as error:
            diagnostics.main(arguments)
        assert error.value.code == 2
    assert not destination.exists()


def test_resume_clear_stop_is_forwarded_to_store(tmp_path, monkeypatch):
    source, destination = tmp_path/"source", tmp_path/"diagnostics"
    source.mkdir()
    cfg = configuration(smoke=True, device="cpu")
    (source/"resolved_config.json").write_text(json.dumps(cfg.mapping()))
    code = diagnostics.sources()
    monkeypatch.setattr(diagnostics, "FAMILY", tmp_path)
    monkeypatch.setattr(diagnostics, "source_plan", lambda root: {"source_identity": "test"})
    monkeypatch.setattr(diagnostics.artifacts, "_identity", lambda root: dict(identity=dict(
        config_hash=cfg.scientific_hash, source_hash=diagnostics.content_hash(code))))
    monkeypatch.setattr(diagnostics, "peer_seconds", lambda root: 0.)
    monkeypatch.setattr(diagnostics, "file_bytes", lambda *args, **kwargs: 0)
    received = []
    def store(root, identity, **kwargs):
        received.append(kwargs)
        raise RuntimeError("store admission reached")
    monkeypatch.setattr(diagnostics.artifacts, "Store", store)
    with pytest.raises(RuntimeError, match="store admission reached"):
        diagnostics.main(["--source-root", str(source), "--root", str(destination),
                          "--device", "cpu", "--resume", "--clear-stop"])
    assert len(received) == 1 and received[0]["resume"] and received[0]["clear_stop"]
    assert not destination.exists()
