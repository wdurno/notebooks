"""CPU-only acceptance of Fix10 compression and historical archive interchange."""

import copy
import io
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from numerical_experiment.picar_alignment_coverage.archive import Archive
from numerical_experiment.picar_head_awac.archive import Archive as OriginalArchive


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(dtype=torch.float64, rank=3, size=17):
    generator = torch.Generator().manual_seed(101019)
    factor = torch.randn(size, rank, generator=generator, dtype=dtype) * 0.2
    diagonal = factor.square().sum(1) + torch.linspace(0.1, 0.5, size, dtype=dtype)
    return Archive(diagonal, factor, rank), generator


def dense(archive):
    return archive.factor @ archive.factor.mT + torch.diag(archive.residual)


def assert_state_equal(actual, expected):
    for name in ("diagonal", "factor"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    assert actual["rank"] == expected["rank"]
    assert actual["update_diagnostics"] == expected["update_diagnostics"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rank", [0, 1, 3, 10])
def test_diagonal_residual_trace_psd_and_diagnostics(dtype, rank):
    archive, generator = fixture(dtype, rank)
    for _ in range(3):
        fresh = torch.randn(17, 9, generator=generator, dtype=dtype) * 0.3
        expected = 0.8 * archive.diagonal.double() + 0.2 * fresh.double().square().sum(1)
        diagnostic = archive.update(fresh, 0.8, 0.2)
        torch.testing.assert_close(archive.diagonal, expected.to(dtype), rtol=0, atol=0)
        torch.testing.assert_close(dense(archive).diagonal(), archive.diagonal)
        torch.testing.assert_close(archive.residual, archive.diagonal - archive.factor.square().sum(1))
        assert bool((archive.residual >= 0).all())
        assert float(torch.linalg.eigvalsh(dense(archive).double()).min()) >= -1e-12
        assert diagnostic["trace"] == pytest.approx(float(expected.sum()), rel=1e-6)
        assert diagnostic["decomposition_precision"] == "float64"
        assert diagnostic["compression_method"] == Archive.COMPRESSION_METHOD
        assert diagnostic["fallback_count"] == 0
        assert diagnostic["compression_seconds"] >= 0
        json.dumps(diagnostic, allow_nan=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ordinary_spectrum_matches_historical_represented_operations(dtype):
    archive, generator = fixture(dtype)
    historical = OriginalArchive.from_state_dict(archive.state_dict(), dtype=dtype)
    fresh = torch.randn(17, 7, generator=generator, dtype=dtype)
    current = archive.update(fresh, 0.7, 0.3)
    original = historical.update(fresh, 0.7, 0.3)
    vector = torch.randn(17, generator=generator, dtype=dtype)
    damping = torch.linspace(0.1, 0.5, 17, dtype=dtype)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-11
    for actual, expected in ((dense(archive), dense(historical)),
                             (archive.matvec(vector), historical.matvec(vector)),
                             (archive.quadratic(vector), historical.quadratic(vector)),
                             (archive.solve(vector, damping), historical.solve(vector, damping))):
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    assert current["compression_tail_trace"] == pytest.approx(original["compression_tail_trace"], rel=tolerance)


def test_no_truncation_recovers_the_original_full_operator():
    initial, generator = fixture(rank=2)
    archive = Archive(initial.diagonal, initial.factor, rank=10)
    fresh = torch.randn(17, 3, generator=generator, dtype=torch.float64)
    expected = 0.6 * dense(archive) + 0.4 * fresh @ fresh.mT
    diagnostic = archive.update(fresh, 0.6, 0.4)
    torch.testing.assert_close(dense(archive), expected, rtol=1e-12, atol=1e-12)
    assert diagnostic["compression_tail_trace"] == 0


@pytest.mark.parametrize("kind", ["empty", "zero", "dependent", "repeated"])
def test_degenerate_factors_preserve_zero_rows_and_account_for_discarded_mass(kind):
    factor = torch.zeros(12, 6, dtype=torch.float64)
    if kind == "dependent":
        factor[1:7, :] = torch.arange(1, 7, dtype=torch.float64)[:, None]
    elif kind == "repeated":
        factor[1:7, :] = 2 * torch.eye(6, dtype=torch.float64)
    elif kind == "empty":
        factor = factor[:, :0]
    archive = Archive(torch.zeros(12, dtype=torch.float64), rank=3)
    diagnostic = archive.update(factor, 0, 1)
    assert not torch.count_nonzero(archive.factor[0])
    assert not torch.count_nonzero(archive.factor[7:])
    torch.testing.assert_close(archive.diagonal, factor.square().sum(1), rtol=0, atol=0)
    if kind == "repeated":
        assert diagnostic["compression_tail_trace"] == pytest.approx(12.0)
        assert diagnostic["correlated_trace"] == pytest.approx(12.0)
        assert diagnostic["residual_trace"] == pytest.approx(12.0)
    else:
        torch.testing.assert_close(dense(archive), factor @ factor.mT, rtol=1e-12, atol=1e-12)
        assert diagnostic["realized_rank"] == (1 if kind == "dependent" else 0)


@pytest.mark.parametrize("dtype,scales", [
    (torch.float32, [1e15, 1e5, 1.0, 1e-5, 1e-15]),
    (torch.float64, [1e140, 1e70, 1.0, 1e-70, 1e-140]),
])
def test_ill_conditioned_wide_dynamic_range(dtype, scales):
    fresh = torch.zeros(13, 5, dtype=dtype)
    fresh[:5] = torch.diag(torch.tensor(scales, dtype=dtype))
    archive = Archive(torch.zeros(13, dtype=dtype), rank=3)
    diagnostic = archive.update(fresh, 0, 1)
    torch.testing.assert_close(archive.diagonal, fresh.square().sum(1), rtol=1e-6, atol=0)
    torch.testing.assert_close(dense(archive), torch.diag(archive.diagonal), rtol=1e-6, atol=0)
    assert bool((archive.residual >= 0).all())
    assert diagnostic["factor_columns"] == 3
    json.dumps(diagnostic, allow_nan=False)


def test_float64_energy_prevents_avoidable_float32_intermediate_overflow():
    archive = Archive(torch.zeros(3), rank=1)
    fresh = torch.tensor([[1e20], [0.0], [1e-20]])
    archive.update(fresh, 0, 1e-10)
    torch.testing.assert_close(archive.diagonal, (1e-10 * fresh.double().square().sum(1)).float())
    assert torch.isfinite(archive.factor).all()


def test_rank_zero_never_decomposes_and_beta_zero_ignores_unused_energy(monkeypatch):
    archive = Archive(torch.tensor([1.0, 2.0, 3.0]))
    monkeypatch.setattr(torch.linalg, "qr", lambda *a, **k: pytest.fail("rank zero called QR"))
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **k: pytest.fail("rank zero called SVD"))
    fresh = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 10
    expected = 0.6 * archive.diagonal.double() + 0.4 * fresh.double().square().sum(1)
    diagnostic = archive.update(fresh, 0.6, 0.4)
    torch.testing.assert_close(archive.residual, expected.float(), rtol=0, atol=0)
    assert diagnostic["compression_tail_trace"] == pytest.approx(float(0.4 * fresh.double().square().sum()))
    assert diagnostic["largest_discarded_squared_singular_value"] is None
    archive.update(torch.full((3, 5), 1e30), 1, 0)
    torch.testing.assert_close(archive.diagonal, expected.float(), rtol=0, atol=0)


def test_populated_rank64_multichunk_uses_only_small_float64_cores(monkeypatch):
    archive, generator = fixture(rank=64, size=257)
    streamed = Archive.from_state_dict(archive.state_dict(), dtype=torch.float64)
    fresh = torch.randn(257, 79, generator=generator, dtype=torch.float64)
    expected = 0.25 * archive.diagonal + 0.75 * fresh.square().sum(1)
    widths = []
    svd = torch.linalg.svd

    def observe(core, **kwargs):
        widths.append(core.shape)
        assert core.dtype == torch.float64
        assert max(core.shape) <= 64 + archive.FRESH_CHUNK_COLUMNS
        return svd(core, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", observe)
    diagnostic = archive.update(fresh, 0.25, 0.75)
    assert widths[:3] == [(96, 96), (96, 96), (79, 79)]
    assert diagnostic["chunk_sizes"] == [32, 32, 15]
    torch.testing.assert_close(archive.diagonal, expected, rtol=1e-14, atol=1e-14)
    tail = 0.0
    for i, chunk in enumerate(fresh.split(archive.FRESH_CHUNK_COLUMNS, dim=1)):
        tail += streamed.update(chunk, 0.25 if i == 0 else 1.0, 0.75)["compression_tail_trace"]
    torch.testing.assert_close(dense(archive), dense(streamed), rtol=1e-11, atol=1e-11)
    assert diagnostic["compression_tail_trace"] == pytest.approx(tail, rel=1e-12)


@pytest.mark.parametrize("failure", ["qr", "later_svd", "spectrum", "diagnostic", "interrupt", "nonfinite_output", "material_residual"])
def test_failures_are_atomic_including_cached_solve_and_diagnostics(monkeypatch, failure):
    archive, generator = fixture()
    archive.solve(torch.ones(17, dtype=torch.float64), torch.ones(17, dtype=torch.float64))
    before, cache, representation = archive.state_dict(), archive._solve_cache, archive._representation
    fresh = torch.randn(17, 70, generator=generator, dtype=torch.float64)
    original_svd, calls = torch.linalg.svd, []

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    def svd(matrix, **kwargs):
        calls.append(matrix.shape)
        if failure in ("later_svd", "interrupt") and len(calls) == 2:
            if failure == "interrupt":
                raise KeyboardInterrupt("injected interruption")
            fail()
        left, singular, right = original_svd(matrix, **kwargs)
        if failure == "nonfinite_output":
            singular.fill_(float("nan"))
        if failure == "material_residual":
            right *= 4
        return left, singular, right

    if failure == "qr":
        monkeypatch.setattr(torch.linalg, "qr", fail)
    elif failure == "spectrum":
        monkeypatch.setattr(Archive, "_spectrum", fail)
    elif failure == "diagnostic":
        monkeypatch.setattr(Archive, "diagnostics", fail)
    else:
        monkeypatch.setattr(torch.linalg, "svd", svd)
    error = KeyboardInterrupt if failure == "interrupt" else (RuntimeError, FloatingPointError, ValueError)
    with pytest.raises(error):
        archive.update(fresh, 0.8, 0.2)
    assert_state_equal(archive.state_dict(), before)
    assert archive._solve_cache is cache
    assert archive._representation is representation


@pytest.mark.parametrize("kind", ["nan", "inf", "overflow", "bad_weight", "bad_shape"])
def test_invalid_input_and_storage_overflow_leave_state_unchanged(kind):
    archive, _ = fixture(dtype=torch.float32)
    before = archive.state_dict()
    fresh = torch.ones(17, 4)
    alpha, beta = 0.8, 0.2
    if kind in ("nan", "inf"):
        fresh[0, 0] = float(kind)
    elif kind == "overflow":
        fresh *= 1e30
    elif kind == "bad_weight":
        alpha = -1
    else:
        fresh = fresh[:16]
    with pytest.raises(ValueError):
        archive.update(fresh, alpha, beta)
    assert_state_equal(archive.state_dict(), before)


def test_roundoff_correction_is_audited_but_material_negatives_are_rejected():
    factor = torch.full((3, 1), 1 + torch.finfo(torch.float32).eps)
    archive = Archive(torch.ones(3), factor, rank=1)
    diagnostic = archive.diagnostics()
    assert diagnostic["minimum_residual_before_correction"] < 0
    assert diagnostic["negative_residual_mass_before_correction"] > 0
    assert diagnostic["roundoff_corrected_rows"] == 3
    assert bool((archive.residual >= 0).all())
    torch.testing.assert_close(dense(archive).diag(), archive.diagonal, rtol=0, atol=0)
    with pytest.raises(ValueError, match="material negative residual"):
        Archive(torch.ones(3), 2 * factor, rank=1)


def test_non_cpu_decomposition_has_exactly_one_cpu_float64_retry(monkeypatch):
    matrix = torch.arange(24, dtype=torch.float64).reshape(6, 4)
    accelerator = Mock(dtype=torch.float64, device=torch.device("cuda"))
    accelerator.cpu.return_value = matrix
    real_isfinite, real_qr_svd = torch.isfinite, Archive._qr_svd
    calls = []

    def isfinite(value):
        return torch.tensor(True) if value is accelerator else real_isfinite(value)

    def decompose(value):
        calls.append(value)
        if value is accelerator:
            raise RuntimeError("simulated accelerator failure")
        return real_qr_svd(value)

    monkeypatch.setattr(torch, "isfinite", isfinite)
    monkeypatch.setattr(Archive, "_qr_svd", staticmethod(decompose))
    actual, singular, _, route = Archive._decompose(accelerator)
    assert len(calls) == 2 and actual is matrix
    assert route == "cuda:qr_core_svd:cpu_fallback"
    torch.testing.assert_close(singular, torch.linalg.svdvals(matrix))
    monkeypatch.setattr(Archive, "_qr_svd", staticmethod(lambda _: (_ for _ in ()).throw(RuntimeError("failed"))))
    with pytest.raises(RuntimeError, match="failed"):
        Archive._decompose(accelerator)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_historical_and_repaired_state_interchange_resume_and_independence(tmp_path, dtype):
    archive, generator = fixture(dtype)
    legacy = OriginalArchive.from_state_dict(archive.state_dict(), dtype=dtype)
    archive = Archive.from_state_dict(legacy.state_dict(), dtype=dtype)
    assert type(archive) is Archive
    fresh = torch.randn(17, 45, generator=generator, dtype=dtype)
    archive.update(fresh, 0.8, 0.2)
    state = archive.state_dict()
    assert set(state) == {"diagonal", "factor", "rank", "update_diagnostics"}
    path = tmp_path / "archive.pt"
    torch.save(state, path)
    restored = Archive.from_state_dict(torch.load(path, weights_only=True), dtype=dtype)
    old_loader = OriginalArchive.from_state_dict(state, dtype=dtype)
    assert_state_equal(restored.state_dict(), archive.state_dict())
    torch.testing.assert_close(dense(old_loader), dense(archive), rtol=0, atol=0)
    assert restored.diagnostics() == archive.diagnostics()
    archive.update(fresh, 0.975, 0.025)
    restored.update(fresh, 0.975, 0.025)
    torch.testing.assert_close(dense(restored), dense(archive), rtol=0, atol=0)
    state["diagonal"].zero_()
    state["factor"].zero_()
    state["update_diagnostics"].clear()
    assert bool((archive.diagonal > 0).all())
    assert restored.diagnostics()["alpha"] == 0.975


def test_parent_wrapper_retirement_failure_and_reload_are_exactly_once(monkeypatch):
    from numerical_experiment.picar_alignment_coverage.learner import Learner
    from numerical_experiment.picar_head_awac.learner import Recipe
    from numerical_experiment.picar_head_awac.model import Heads

    recipe = Recipe(rank=3, steps=3, fd_strength=1.0)
    learner = Learner(Heads(hidden=4, width=2), recipe, 1010, "td_fd")
    record = {"feature": torch.tensor([1.0, -0.2, 0.3, 0.7]), "action": torch.zeros(7),
              "next_feature": torch.tensor([0.2, 0.1, -0.3, 0.4]), "reward": torch.tensor(0.4),
              "discount": torch.tensor(0.9), "return": torch.tensor(0.8), "arrival": 0}
    pristine = copy.deepcopy(learner.state_dict())
    original = torch.linalg.svd

    def fail(*args, **kwargs):
        raise RuntimeError("retirement failed")

    monkeypatch.setattr(torch.linalg, "svd", fail)
    with pytest.raises(RuntimeError, match="retirement failed"):
        learner.retire(record)
    assert learner.retired == 0
    assert_state_equal(learner.archive.state_dict(), pristine["archive"])
    # The caller's transaction reload restores the Fisher RNG as well as cursors.
    monkeypatch.setattr(torch.linalg, "svd", original)
    learner.load_state_dict(pristine)
    assert type(learner.archive) is Archive
    learner.retire(record)
    committed = copy.deepcopy(learner.state_dict())
    resumed = Learner(Heads(hidden=4, width=2), recipe, 1010, "td_fd")
    resumed.load_state_dict(committed)
    assert resumed.retired == learner.retired == 1
    metric = learner.fit([record], 2)
    resumed_metric = resumed.fit([record], 2)
    assert len(metric["inner"]) == 3
    assert metric["inner"] == resumed_metric["inner"]
    assert metric["inner"][-1]["ewc"] > 0
    assert all(row["fd"] >= 0 and row["ewc_proposal_difference"] > 0 for row in metric["inner"])
    torch.testing.assert_close(learner.vector, resumed.vector, rtol=0, atol=0)
    learner.retire(record)
    resumed.retire(record)
    assert resumed.retired == learner.retired == 2
    torch.testing.assert_close(dense(learner.archive), dense(resumed.archive), rtol=0, atol=0)


def test_saved_fix9_g2_retirement_when_checkpoint_is_available():
    from numerical_experiment.picar_head_awac.learner import Learner, Recipe
    from numerical_experiment.picar_head_awac.model import Heads
    from numerical_experiment.picar_head_rank.numerics import _initial_factor
    from numerical_experiment.picar_head_rank.reuse import verify_file

    root = Path(__file__).resolve().parents[2] / "cache/numerical_experiment/picar/phase3/spatial-student-fix9-v3"
    transaction = root / "units/trajectory-587889521aa6/transactions/383ee8c3ac62463aa67c6ac539e6b27b"
    if not (transaction / "state.pt").is_file():
        pytest.skip("optional read-only Fix9 checkpoint is not in this checkout")
    verify_file(transaction / "manifest.json", {
        "bytes": 1249, "sha256": "028bf2724f6047631d91bccaf5eb9c3a2f56973945a3c2fb922d3b26811c239e"})
    manifest = json.loads((transaction / "manifest.json").read_text())
    assert manifest["recovery_state"]["bytes"] < 8 * 1024 * 1024
    verify_file(transaction / "state.pt", manifest["recovery_state"])
    state = torch.load(io.BytesIO((transaction / "state.pt").read_bytes()), map_location="cpu", weights_only=True)
    saved, record = state["learner"], state["replay"][0]
    learner = Learner(Heads(hidden=record["feature"].numel()), Recipe(**saved["recipe"]), 0, saved["method"])
    learner.load_state_dict(saved)
    fresh = _initial_factor(learner, record)
    archive = Archive.from_state_dict(saved["archive"])
    assert archive.factor.shape == (4193, 64)
    expected = 0.975 * archive.diagonal.double() + 0.025 * fresh.double().square().sum(1)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        # LAPACK/backend details can change whether the old SVD converges.
        historical = OriginalArchive.from_state_dict(saved["archive"])
        before = historical.state_dict()
        try:
            historical.update(fresh, 0.975, 0.025)
        except torch.linalg.LinAlgError:
            assert_state_equal(historical.state_dict(), before)
        diagnostic = archive.update(fresh, 0.975, 0.025)
    finally:
        torch.set_num_threads(previous)
    torch.testing.assert_close(archive.diagonal, expected.float(), rtol=0, atol=0)
    assert bool((archive.residual >= 0).all())
    assert diagnostic["fallback_count"] == 0
    assert diagnostic["factor_columns"] == 64
    json.dumps(diagnostic, allow_nan=False)


def storage_boundary_state():
    generator = torch.Generator().manual_seed(320064)
    factor = torch.randn(31, 5, generator=generator)
    diagonal = factor.square().sum(1)
    assert bool((factor.double().square().sum(1) > diagonal.double()).any())
    return OriginalArchive(diagonal, factor, rank=5).state_dict()


def test_storage_precision_roundoff_is_repaired_before_strict_double_update():
    state = storage_boundary_state()
    archive = Archive.from_state_dict(state)
    expected = archive.diagonal.clone()
    diagnostic = archive.update(torch.empty(31, 0), 1, 0)
    integrity = diagnostic["input_storage_integrity"]
    assert integrity["storage_precision"] == "torch.float32"
    assert integrity["minimum_residual_before_correction"] < 0
    assert integrity["roundoff_corrected_rows"] > 0
    assert integrity["removed_factor_energy"] > 0
    assert integrity["tolerance_eps_multiple"] == 32
    torch.testing.assert_close(archive.diagonal, expected, rtol=0, atol=0)
    assert bool((archive.residual >= 0).all())


def test_float32_checkpoint_promotion_uses_source_precision_and_keeps_diagonal():
    state = storage_boundary_state()
    before = copy.deepcopy(state)
    promoted = Archive.from_state_dict(state, dtype=torch.float64)
    torch.testing.assert_close(promoted.diagonal, state["diagonal"].double(), rtol=0, atol=0)
    assert bool((promoted.residual >= 0).all())
    assert promoted.diagnostics()["load_storage_integrity"]["roundoff_corrected_rows"] > 0
    tolerance = 32 * torch.finfo(torch.float32).eps
    torch.testing.assert_close(promoted.factor, state["factor"].double(), rtol=tolerance, atol=0)
    assert_state_equal(state, before)
    restored = Archive.from_state_dict(promoted.state_dict(), dtype=torch.float64)
    assert_state_equal(restored.state_dict(), promoted.state_dict())
    # Manually cast tensors have no FP32 provenance; strict double remains strict.
    with pytest.raises(ValueError, match="material negative residual"):
        Archive(state["diagonal"].double(), state["factor"].double(), rank=5)
    bad = copy.deepcopy(state)
    bad["diagonal"] *= 0.99
    with pytest.raises(ValueError, match="material negative residual"):
        Archive.from_state_dict(bad, dtype=torch.float64)


def test_post_qr_float64_validation_does_not_use_storage_epsilon(monkeypatch):
    archive = Archive(torch.zeros(7), rank=3)
    fresh = torch.arange(21, dtype=torch.float32).reshape(7, 3) / 13
    original = torch.linalg.svd
    before = archive.state_dict()

    def perturb(matrix, **kwargs):
        left, singular, right = original(matrix, **kwargs)
        return left, singular, right * (1 + 1e-8)

    monkeypatch.setattr(torch.linalg, "svd", perturb)
    with pytest.raises(ValueError, match="material negative residual"):
        archive.update(fresh, 0, 1)
    assert_state_equal(archive.state_dict(), before)


def test_realistic_width128_initial_fisher_32_inserts_and_resume():
    from numerical_experiment.picar_alignment_coverage.config import seed
    from numerical_experiment.picar_alignment_coverage.learner import Learner
    from numerical_experiment.picar_coaching.config import recipe
    from numerical_experiment.picar_head_awac.model import Heads
    from numerical_experiment.picar_head_rank.numerics import _initial_factor

    cfg = recipe()
    learner = Learner(Heads(hidden=128, seed=seed("heads")), cfg, seed("resource_learner"), "td_fd")
    generator = torch.Generator().manual_seed(seed("resource_records"))
    records = [{"id": f"profile:{i}", "feature": torch.randn(128, generator=generator),
                "next_feature": torch.randn(128, generator=generator), "action": torch.randn(7, generator=generator),
                "return": torch.tensor(0.1), "reward": torch.tensor(0.01), "discount": torch.tensor(0.98),
                "arrival": i, "visits": 0} for i in range(65)]
    expected = torch.zeros(len(learner.ltm), dtype=torch.float64)
    corrected_rows, resumed = 0, None
    for i in range(32):
        factor = _initial_factor(learner, records[i])
        alpha, beta = i / (i + 1), 1 / (i + 1)
        expected = (alpha * expected + beta * factor.double().square().sum(1)).float().double()
        diagnostic = learner.archive.update(factor, alpha, beta)
        corrected_rows += diagnostic["input_storage_integrity"]["roundoff_corrected_rows"]
        torch.testing.assert_close(learner.archive.diagonal.double(), expected, rtol=0, atol=0)
        assert bool((learner.archive.residual >= 0).all())
        if resumed is not None:
            other = _initial_factor(resumed, records[i])
            torch.testing.assert_close(other, factor, rtol=0, atol=0)
            resumed.archive.update(other, alpha, beta)
        if i == 15:
            resumed = Learner(Heads(hidden=128, seed=seed("heads")), cfg, seed("resource_learner"), "td_fd")
            resumed.load_state_dict(copy.deepcopy(learner.state_dict()))
            # Precision promotion at an actual initialization checkpoint.
            promoted = Archive.from_state_dict(learner.archive.state_dict(), dtype=torch.float64)
            torch.testing.assert_close(promoted.diagonal, learner.archive.diagonal.double(), rtol=0, atol=0)
    assert corrected_rows > 0
    assert learner.archive.factor.shape == (4193, 64)
    torch.testing.assert_close(resumed.archive.diagonal, learner.archive.diagonal, rtol=0, atol=0)
    torch.testing.assert_close(resumed.archive.factor, learner.archive.factor, rtol=0, atol=0)
