import pytest

from numerical_experiment.picar_benchmark import campaign, phase2_pilot, storage


def test_phase2_dispatch_requires_passed_readiness_and_exact_frozen_policy(tmp_path):
    src = tmp_path / "confirmation"
    with pytest.raises(campaign.Held, match="three sealed"):
        phase2_pilot.qualified_model(src)
    src.mkdir()
    model = tmp_path / "original.pt"
    model.write_bytes(b"qualified policy fixture")
    good = dict(counts={"stop": [46, 50], "passage": [47, 50]}, expiry=0)
    gates = {
        "incumbent-ready": dict(results={"nominal": good, "jitter": good}, model=str(model),
                                model_sha256=storage.digest(model)),
        "incumbent-initialized": dict(probe_penalty=.001, fisher_trace=3., retired=0),
        "fresh-critic-gate": dict(passed=True),
    }
    for name, receipt in gates.items():
        with storage.unit(src, name) as pending:
            storage.write(pending / "summary.json", receipt)
    assert phase2_pilot.qualified_model(src) == model
    model.write_bytes(b"modified policy fixture")
    with pytest.raises(RuntimeError, match="policy changed"):
        phase2_pilot.qualified_model(src)
