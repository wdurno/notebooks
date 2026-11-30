"""CPU-only saved-history contrasts, sealed restoration and exact probe recovery."""

import copy
import csv
import json
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

from numerical_experiment import picar_incumbent_language_probe as probe
from numerical_experiment.picar.models import STMLinear, batch_digest, render_context
from numerical_experiment.picar.storage import RunCollisionError, RunStore
from numerical_experiment.picar_head_awac.data import pack_history, unpack_history
from numerical_experiment.picar_head_rank.reuse import load_state, receipt


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.))
        self.provenance = {"kind": "cpu-fake", "checkpoint_manifest": {"sha256": "fake-pinned-model"}}
        self.calls = []

    def clear_caches(self):
        pass

    def inference_features(self, batch, *, role):
        assert role == "learner" and not torch.is_grad_enabled() and not self.training
        self.calls.append(batch_digest(batch))
        features = []
        for j in range(batch["images"].shape[1]):
            instructions = json.loads(render_context(batch, 0, j))["instructions"]
            text = instructions[-1]["text"]
            direction = -1. if text == probe.CUES["left"] else 1. if text == probe.CUES["right"] else 0.
            features.append(torch.stack((batch["images"][0, j].mean(), self.scale * direction)))
        return torch.stack(features)[None], {}


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        generator = torch.Generator().manual_seed(731)
        self.projection = STMLinear(7, 2, stm_rank=1, generator=generator)
        self.recurrent = STMLinear(2, 2, stm_rank=1, generator=generator)
        self.action_head = STMLinear(2, 7, stm_rank=1, generator=generator)
        self.return_head = STMLinear(2, 3, stm_rank=1, generator=generator)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if ".ltm." in name:
                    parameter.zero_()
            self.projection.ltm.weight[0, 1] = 1.
            self.projection.ltm.weight[1, 0] = 1.
            self.recurrent.ltm.weight.copy_(torch.eye(2))
            self.action_head.ltm.weight[0, 0] = -2.
            self.action_head.ltm.weight[1, 0] = 2.
            self.action_head.ltm.bias[2] = .5

    def _run(self, batch, semantic):
        assert not torch.is_grad_enabled() and not self.training
        assert all(not p.requires_grad for p in self.parameters())
        inputs = torch.cat((semantic, batch["executed_actions"], batch["elapsed"]), -1)
        hidden = self.recurrent(self.projection(inputs)[:, -1]).tanh()
        return {"action_mean": self.action_head(hidden), "return_logits": self.return_head(hidden)}, (hidden, hidden)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unit test must not load Qwen, initialize CUDA or train")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr("numerical_experiment.picar.models.load_qwen_model", forbidden)
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def history(index=0):
    return {"images": torch.full((1, 3, 3, 4, 5), index / 255),
        "executed_actions": torch.arange(12).reshape(1, 3, 4).float() * .001,
        "elapsed": torch.tensor([[[.1], [.2], [.3]]]),
        "start_time": torch.tensor([0.]), "decision_time": torch.tensor([[.1, .3, .6]]),
        "episode_deadline": torch.tensor([20.]),
        "contexts": [[{"text": "Old completed cue", "issued_at": 0., "completed_at": .2},
                      {"text": "Old active cue", "issued_at": .4}]],
        "status_events": [[{"text": "old status", "available_at": .5, "kind": "robot_status"}]],
        "coaching_instruction_ids": [["old-cue"]]}


def sealed(path, config, state, summary):
    with RunStore(path, config, checkpoint_policy="journal-v1") as store:
        store.checkpoint(state)
        store.complete(summary)
    return path


def tree(*roots):
    return {str(p): p.read_bytes() for root in roots for p in Path(root).rglob("*") if p.is_file()}


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    base = Student().eval()
    source_parameters = {n: p.detach().clone() for n, p in base.named_parameters()}
    with torch.no_grad():
        source_parameters["encoder.scale"].fill_(3.)
        source_parameters["action_head.ltm.bias"][0] = .3
    source = sealed(tmp_path / "old-source", {"test": "source"}, {"parameters": source_parameters},
                    {"runtime": base.encoder.provenance})
    assets = {"parameters": source_parameters, "paths": {"source_features": str(source)},
              "receipts": {"old-source": receipt(source)}}
    monkeypatch.setattr(probe, "resolve", lambda *args: copy.deepcopy(assets))
    config = {"source": str(source), "rank_source": str(source), "model_path": str(tmp_path / "model"),
              "sources": {"src/robotics/actions.py": probe.sha256_file(probe.PROJECT / "src/robotics/actions.py")}}
    with RunStore(root / "orchestration", config, checkpoint_policy="journal-v1") as parent:
        parent.checkpoint({"status": "development_complete", "charged_seconds": 4000.})
    (root / "progress.json").write_text(json.dumps({"status": "development_complete", "active_unit": None}))
    dataset = root / "units/original_dataset-test"
    records = []
    with RunStore(dataset, {"operation": "original_dataset"}, checkpoint_policy="journal-v1") as store:
        for i in range(9):
            records.append({"id": f"original:{i}", "episode_id": f"episode:{i}",
                "origin": "original", "validation": i >= 3,
                "history": pack_history(history(i), store.frames)})
        store.checkpoint({"records": records, "done": True})
        store.complete({"operation": "original_dataset", "settings": {}})
    fits = {}
    for protocol in ("adam001-12", "retention-repair-adam0003-24"):
        for condition in ("U", "G"):
            parameters = {n: p.clone() for n, p in source_parameters.items() if not n.startswith("encoder.")}
            parameters["action_head.ltm.weight"] *= 1.1 if condition == "U" else 1.2
            settings = {"condition": condition, "protocol": protocol}
            path = root / f"units/distillation-{condition}-{protocol}"
            sealed(path, {"operation": "distillation", "settings": settings},
                {"done": True, "selected_parameters": parameters,
                 "parameters": {n: v + 99 for n, v in parameters.items()}},
                {"operation": "distillation", "settings": settings, "selected_epoch": 2})
            fits[str(path)] = parameters
    # Unsealed states are deliberately not admitted as diagnostic candidates.
    (root / "units/distillation-incomplete").mkdir()
    (root / "units/distillation-incomplete/summary.json").write_text(json.dumps({"operation": "distillation"}))
    models, paths = [], []

    def loader(model_path, offline):
        paths.append((model_path, offline))
        result = Student().eval()
        models.append(result)
        return result

    monkeypatch.setattr(probe, "_load_model", loader)
    return {"root": root, "source": source, "assets": assets, "fits": fits,
            "records": records, "models": models, "paths": paths, "config": config,
            "dataset": dataset}


def test_cues_preserve_covariates_are_causal_and_have_diagnostic_only_ids():
    raw = history(8)
    before = probe._digest(raw)
    batches = {cue: probe.cue_history(raw, cue, "original:8") for cue in probe.CUES}
    for cue, batch in batches.items():
        assert all(torch.equal(raw[k], batch[k]) for k in probe.COVARIATES)
        assert batch["status_events"] == [[]]
        assert batch["contexts"][0][0] == {"text": probe.TASK, "issued_at": 0.}
        for j in range(2):
            assert render_context(batch, 0, j) == render_context(batches["none"], 0, j)
        visible = json.loads(render_context(batch, 0, 2))["instructions"]
        assert all(e["status"] == "active" for e in visible)
        if cue != "none":
            assert visible[-1]["text"] == probe.CUES[cue]
            assert visible[-1]["issued_at"] == float(raw["decision_time"][0, -1])
        renamed = copy.deepcopy(batch)
        renamed["coaching_instruction_ids"] = [["arbitrary-renamed-diagnostic-id"]]
        assert batch_digest(batch) == batch_digest(renamed)
    assert len({batch_digest(b) for b in batches.values()}) == 4
    assert probe._digest(raw) == before


def test_selection_excludes_training_and_new_data_and_is_order_independent(campaign):
    records = campaign["records"]
    selected = probe.select_histories(records)
    extra = [{**records[0], "id": "new:0", "origin": "new", "validation": True}]
    assert [r["id"] for r in selected] == [r["id"] for r in probe.select_histories(list(reversed(records)) + extra)]
    assert len(selected) == 3 and all(r["validation"] and r["origin"] == "original" for r in selected)
    assert not {r["episode_id"] for r in selected} & {r["episode_id"] for r in records if not r["validation"]}
    with pytest.raises(ValueError, match="overlap training"):
        probe.select_histories(records + [{**records[0], "id": "leak", "validation": True}])
    with pytest.raises(ValueError, match="three original"):
        probe.select_histories(records[:4])


def test_full_probe_uses_selected_sources_reports_signs_and_never_changes_parent(campaign):
    root = campaign["root"]
    source_before = tree(root / "orchestration", root / "units", campaign["source"])
    progress_before = (root / "progress.json").read_bytes()
    result = probe.run(root, offline=True)
    output = root / "diagnostics/language-probe-v1"
    assert not (root / "orchestration/COMPLETED").exists()
    assert tree(root / "orchestration", root / "units", campaign["source"]) == source_before
    assert (root / "progress.json").read_bytes() == progress_before
    assert result["new_training_observations"] == 0
    assert len(result["rows"]) == 60 and len(result["contrasts"]) == 15
    assert result["row_count"] == 60 and result["candidate_count"] == 5
    assert result["numerics"]["representation_device"] == result["numerics"]["encoder_device"] == "cpu"
    assert len(campaign["models"][0].encoder.calls) == 12
    assert campaign["paths"] == [(campaign["config"]["model_path"], True)]
    for group in result["contrasts"]:
        assert group["left_has_negative_steering"] and group["right_has_positive_steering"]
        assert group["left_minus_none_degrees"] < 0 < group["right_minus_none_degrees"]
        assert group["response_amplitude_degrees"] > 0
        assert not group["straightening_reduces_abs_steering"]
        assert group["straightening_abs_reduction_degrees"] == 0.
    frames = probe.FrameStore(campaign["dataset"] / "frames", readonly=True)
    for row in result["rows"]:
        record = next(r for r in campaign["records"] if r["id"] == row["history_id"])
        expected = probe._restore_model(campaign["assets"], None, True)
        if row["condition"] != "I":
            probe.restore_representation(expected, campaign["fits"][row["candidate"]])
        batch = probe.cue_history(unpack_history(record["history"], frames), row["cue"], record["id"])
        with torch.no_grad():
            semantic, _ = expected.encoder.inference_features(batch, role="learner")
            actual, _ = probe._evaluate(expected, batch, semantic)
        assert row["logits"] == actual["logits"]
        assert row["controls"] == actual["controls"]
        assert row["probabilities"] == actual["probabilities"] and len(row["probabilities"]) == 8
        assert row["representation_unchanged"]
        assert row["selected_epoch"] == (None if row["condition"] == "I" else 2)
        if row["cue"] == "none":
            assert row["encoder_delta_l2"] == row["recurrent_delta_l2"] == 0.
        elif row["cue"] in {"left", "right"}:
            assert row["encoder_delta_l2"] > 0 and row["recurrent_delta_l2"] > 0
    assert (output / "producer.py").read_bytes() == Path(probe.__file__).read_bytes()
    assert probe.sha256_file(output / "producer.py") == result["helper_sha256"]
    saved = load_state(output)
    assert saved["cursor"] == 60 and len(saved["semantic"]) == 12
    assert saved["producer_bytes"] == (output / "producer.py").read_bytes()
    with (output / "probe_rows.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 60
    assert 0 < result["probe_seconds"] <= result["active_seconds"] == result["duration_seconds"]
    config = json.loads((output / "config.json").read_text())
    assert config["parent_checkpoint"] == json.loads((root / "orchestration/CURRENT.json").read_text())
    assert all(r["unit"] != str(root / "orchestration") for r in result["source_receipts"].values())


def test_pause_resume_has_exact_rows_no_repeated_inference_and_completed_run_is_immutable(campaign, monkeypatch):
    root = campaign["root"]
    output = root / "diagnostics/language-probe-v1"
    reference = probe.run(root, output=root / "diagnostics/reference")
    original = RunStore.checkpoint

    def stop_at_five(store, state, **kwargs):
        result = original(store, state, **kwargs)
        if store.root == output and state.get("cursor") == 5:
            (output / "STOP").write_text("requested")
        return result

    monkeypatch.setattr(RunStore, "checkpoint", stop_at_five)
    before = tree(root / "orchestration", root / "units", campaign["source"])
    with pytest.raises(InterruptedError, match="probe checkpointed"):
        probe.run(root)
    assert not (output / "COMPLETED").exists()
    assert json.loads((output / "progress.json").read_text())["status"] == "paused"
    assert len(campaign["models"][-1].encoder.calls) == 5
    monkeypatch.setattr(RunStore, "checkpoint", original)
    (output / "STOP").unlink()
    result = probe.run(root, resume=True)
    assert len(campaign["models"][-1].encoder.calls) == 7
    assert [r["row_id"] for r in result["rows"]] == list(range(60))
    ignore = {"probe_seconds"}
    assert [{k: v for k, v in r.items() if k not in ignore} for r in result["rows"]] == [
        {k: v for k, v in r.items() if k not in ignore} for r in reference["rows"]]
    assert result["contrasts"] == reference["contrasts"]
    assert tree(root / "orchestration", root / "units", campaign["source"]) == before
    sealed_before = tree(output)
    calls_before = len(campaign["models"])
    # The completed diagnostic remains readable after the parent stage changes.
    (root / "progress.json").write_text(json.dumps({"status": "completed"}))
    assert probe.run(root, resume=True) == result
    assert len(campaign["models"]) == calls_before and tree(output) == sealed_before
    with RunStore(output, json.loads((output / "config.json").read_text()), resume=True,
                  checkpoint_policy="journal-v1") as store:
        with pytest.raises(RuntimeError, match="immutable"):
            store.checkpoint({})


@pytest.mark.parametrize("after_publication", [False, True])
def test_failed_row_publication_resumes_from_durable_cursor(campaign, monkeypatch, after_publication):
    output = campaign["root"] / "diagnostics/language-probe-v1"
    original = RunStore.checkpoint

    def fail(store, state, **kwargs):
        if state.get("cursor") == 3 and kwargs.get("metrics"):
            if after_publication:
                original(store, state, **kwargs)
            raise OSError("injected publication failure")
        return original(store, state, **kwargs)

    monkeypatch.setattr(RunStore, "checkpoint", fail)
    with pytest.raises(OSError, match="injected"):
        probe.run(campaign["root"])
    pointer = json.loads((output / "CURRENT.json").read_text())
    state = torch.load(output / "transactions" / pointer["commit_id"] / "state.pt", weights_only=True)
    assert state["cursor"] == (3 if after_publication else 2)
    monkeypatch.setattr(RunStore, "checkpoint", original)
    result = probe.run(campaign["root"], resume=True)
    assert [r["row_id"] for r in result["rows"]] == list(range(60))
    with (output / "metrics.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 60


def test_rejects_live_parent_wrong_stage_collisions_and_parent_outputs(campaign):
    root = campaign["root"]
    with RunStore(root / "orchestration", campaign["config"], resume=True, checkpoint_policy="journal-v1"):
        with pytest.raises(RuntimeError, match="wait for --stage development"):
            probe.run(root)
    assert not (root / "diagnostics").exists()
    (root / "progress.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError, match="development_complete"):
        probe.run(root)
    (root / "progress.json").write_text(json.dumps({"status": "development_complete"}))
    for output in (root, root / "units/probe", root / "orchestration"):
        with pytest.raises(ValueError, match="separate"):
            probe.run(root, output=output)
    probe.run(root)
    with pytest.raises(RunCollisionError):
        probe.run(root)


def test_mutation_is_detected_before_row_commit_and_different_model_is_rejected(campaign, monkeypatch):
    original = Student._run

    def mutate(self, *args):
        result = original(self, *args)
        self.action_head.ltm.weight.add_(1.)
        return result

    monkeypatch.setattr(Student, "_run", mutate)
    with pytest.raises(ValueError, match="mutated representation"):
        probe.run(campaign["root"])
    assert json.loads((campaign["root"] / "diagnostics/language-probe-v1/progress.json").read_text())["cursor"] == 0
    monkeypatch.setattr(Student, "_run", original)
    campaign["assets"]["paths"]["source_features"] = str(sealed(campaign["root"].parent / "different-model",
        {"test": "wrong-model"}, {}, {"runtime": {"checkpoint_manifest": {"sha256": "different"}}}))
    with pytest.raises(ValueError, match="checkpoint differs"):
        probe._restore_model(campaign["assets"], None, True)


def test_cli_stop_status_and_model_override(campaign, monkeypatch, capsys):
    root = campaign["root"]
    output = root / "diagnostics/language-probe-v1"
    (output).mkdir(parents=True)
    (output / "STOP").write_text("before start")
    with pytest.raises(RunCollisionError):
        probe.run(root)
    (output / "STOP").unlink()
    output.rmdir()
    probe.run(root, model_path=root / "override", offline=True)
    assert campaign["paths"][0] == (str(root / "override"), True)
    monkeypatch.setattr(sys, "argv", ["probe", "status", "--campaign", str(root)])
    probe.main()
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    monkeypatch.setattr(sys, "argv", ["probe", "stop", "--campaign", str(root)])
    with pytest.raises(ValueError, match="existing incomplete"):
        probe.main()
    monkeypatch.setattr(sys, "argv", ["probe", "stop", "--campaign", str(root), "--output", str(root / "orchestration")])
    with pytest.raises(ValueError, match="separate"):
        probe.main()
