import threading
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_timely_coaching import teacher


def stub():
    value = object.__new__(teacher.SchemaTeacher)
    value.prompt, value.last_diagnostic = "frozen prompt", {}
    return value


def test_valid_response_is_unchanged_and_invalid_response_gets_one_format_retry(monkeypatch):
    value, prompts, target = stub(), [], object()

    def distribution(self, history, *, probability_floor):
        prompts.append(self.prompt)
        self.last_diagnostic = {"raw_text": ['{"action":"reverse-forward"}']}
        if len(prompts) == 1:
            raise ValueError("unknown action or nontext status")
        return target

    monkeypatch.setattr(teacher.Teacher, "distribution", distribution)
    assert value.distribution({}, probability_floor=.001) is target
    assert prompts == ["frozen prompt", "frozen prompt" + teacher.FORMAT_REMINDER]
    assert value.prompt == "frozen prompt"
    assert len(value.last_diagnostic["schema_attempts"]) == 1
    assert value.last_diagnostic["schema_recovery"] == "format-reminder"
    prompts.clear()
    monkeypatch.setattr(teacher.Teacher, "distribution", lambda *args, **kwargs: target)
    assert value.distribution({}, probability_floor=.001) is target
    assert value.last_diagnostic == {}


def test_two_invalid_generations_use_qwen_finite_choice_not_a_fabricated_stop(monkeypatch):
    value, calls, target = stub(), [], object()

    def invalid(self, *args, **kwargs):
        calls.append("native")
        self.last_diagnostic = {"raw_text": ["invalid"]}
        raise ValueError("role did not produce JSON")

    def finite(history, **kwargs):
        calls.append("finite")
        value.last_diagnostic = {"actions": [1]}
        return target

    monkeypatch.setattr(teacher.Teacher, "distribution", invalid)
    value._finite_choice = finite
    assert value.distribution({}, probability_floor=.001) is target
    assert calls == ["native", "native", "finite"]
    assert value.last_diagnostic["schema_recovery"] == "eight-action-choice"
    assert len(value.last_diagnostic["schema_attempts"]) == 2
    assert value.prompt == "frozen prompt"


def test_input_failures_are_not_retried_or_relabelled(monkeypatch):
    value = stub()
    monkeypatch.setattr(teacher.Teacher, "distribution",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("context exceeds limit")))
    value._finite_choice = lambda *a, **k: pytest.fail("input failure must propagate")
    with pytest.raises(ValueError, match="context exceeds limit"):
        value.distribution({}, probability_floor=.001)
    assert value.prompt == "frozen prompt"


def test_finite_fallback_uses_recorded_eight_action_qwen_scores(monkeypatch):
    value = stub()
    calls = []
    value.frames, value.max_pixels = 1, 19200
    value.encoder = SimpleNamespace(_lock=threading.RLock(), encode_processed=lambda x, role: calls.append(role) or x)
    monkeypatch.setattr(teacher, "teacher_context", lambda x: x)
    monkeypatch.setattr(teacher, "prepare_conversation", lambda encoder, batch, prompt, **kw: calls.append(prompt) or {})
    monkeypatch.setattr(teacher, "last_features", lambda x, y: x)
    monkeypatch.setattr(teacher, "vocabulary_scores", lambda encoder, features, labels:
                        (torch.tensor([[0., 0., 0., 1., 0., 0., 0., 0.]]), {"labels": list(labels)}))
    target = value._finite_choice({}, probability_floor=.001)
    assert target.original_probabilities.argmax().item() == 3
    assert "3=drive-backward" in calls[0] and calls[1] == "teacher"
    assert value.last_diagnostic["actions"] == [3]
