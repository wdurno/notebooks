import ast
import copy
import inspect
import threading
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment import picar_current_context_tokens as repair
from numerical_experiment import picar_current_context_budget as budget
from numerical_experiment.picar_current_context import campaign
from numerical_experiment.picar_action_delivery.session import DeliverySession
from numerical_experiment.picar_alignment_coverage.model import canonical_inputs


def boundary(**changes):
    return {"failure": repair.OVERFLOW, "open": None, "prediction": None,
            "pending_command": None, "pending": [], "terminal": False,
            "next_sequence": 21, "worker": {"backend": {"highwater": 20}}, **changes}


def test_allowance_does_not_rewrite_budget_identity_or_any_other_scientific_ast():
    original = inspect.getsource(campaign.run)
    tree = ast.parse(repair.runner_source(original))

    class Undo(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "load_qwen_model":
                next(k for k in node.keywords if k.arg == "max_tokens").value = ast.Constant(2048)
            return self.generic_visit(node)

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "verify_allowance":
                return None
            return node

        def visit_Assign(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "trajectory_type":
                return None
            return self.generic_visit(node)

    restored = Undo().visit(tree)
    assert ast.dump(restored, include_attributes=False) == ast.dump(
        ast.parse(budget.runner_source(original)), include_attributes=False)
    assert campaign.MAX_HOURS == 24.
    runner, _ = repair.build_runner(campaign)
    assert runner.__globals__["fresh_budget"] is budget.fresh_budget
    with pytest.raises(ValueError, match="input-token allowance"):
        repair.runner_source(original.replace("max_tokens=2048", "max_tokens=2049"))


class Processor:
    def __init__(self, count):
        self.count = count
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append(messages)
        return repr(messages)

    def __call__(self, **kwargs):
        return {"input_ids": torch.arange(self.count)[None],
                "attention_mask": torch.ones(1, self.count),
                "pixel_values": kwargs["images"][0], "image_grid_thw": torch.tensor([[1, 8, 11]])}


def history():
    return {"images": torch.zeros(1, 1, 3, 4, 4), "executed_actions": torch.zeros(1, 1, 4),
            "elapsed": torch.zeros(1, 1, 1), "contexts": [[{"text": "Turn left now.", "issued_at": 0.}]]}


def test_guard_extension_preserves_tokens_images_active_instruction_and_strict_new_bound():
    processor = Processor(2048)
    base = SimpleNamespace(processor=processor, context_length=4, max_context_chars=4096, max_tokens=2048)
    old = canonical_inputs(base, history())
    base.max_tokens = repair.MAX_TOKENS
    new = canonical_inputs(base, history())
    assert all(torch.equal(old[k], new[k]) for k in old)
    assert processor.messages[0] == processor.messages[1]
    assert "Turn left now." in str(processor.messages[-1])
    processor.count = 2056
    assert canonical_inputs(base, history())["input_ids"].shape[1] == 2056
    base.max_tokens = 2048
    with pytest.raises(ValueError, match="no silent truncation"):
        canonical_inputs(base, history())
    base.max_tokens = repair.MAX_TOKENS
    processor.count = repair.MAX_TOKENS+1
    with pytest.raises(ValueError, match="no silent truncation"):
        canonical_inputs(base, history())


@pytest.mark.parametrize("change", [{"open": {}}, {"prediction": {}}, {"pending_command": {}},
    {"pending": [1]}, {"terminal": True}, {"next_sequence": 22}])
def test_ambiguous_or_unharvested_overflow_boundary_is_never_retried(change):
    with pytest.raises(ValueError, match="fully harvested"):
        repair.recovery_boundary(boundary(**change))


def test_restore_clears_only_known_failure_in_a_copy_and_keeps_all_sequences(monkeypatch):
    recorded = []
    monkeypatch.setattr(DeliverySession, "restore", lambda self, state: recorded.append(state))
    Session = repair.session_type()
    value = object.__new__(Session)
    state = boundary()
    before = copy.deepcopy(state)
    value.restore(state)
    assert state == before and value._token_boundary
    assert recorded == [{**state, "failure": None}]
    other = boundary(failure="unacknowledged command absent from backend ledger; episode incomplete")
    value.restore(other)
    assert not value._token_boundary and recorded[-1] is other


def test_recovery_reinfers_before_physics_then_opens_only_one_new_command(monkeypatch):
    Session = repair.session_type()
    value = object.__new__(Session)
    value._token_boundary, value._recovery, value._paused = True, True, True
    value._cycle_lock, value._open, value._stop = threading.RLock(), None, threading.Event()
    value._training, value.period_s, value._next_sequence = True, 1., 21
    value._check = lambda: None
    observation, events = object(), []
    value.worker = SimpleNamespace(observe=lambda: observation,
        resume=lambda **kwargs: events.append("resume_physics"))

    def submit(obs):
        assert obs is observation and events == []
        events.append("infer_at_existing_boundary")
        done = threading.Event()
        done.set()
        value._job = {"done": done, "error": None}

    def begin(obs):
        assert obs is observation and events[-1] == "resume_physics"
        events.append("command21")
        value._next_sequence += 1

    value._submit, value._begin, value._control_loop = submit, begin, lambda: None
    value.resume()
    value._control_thread.join(1.)
    assert events == ["infer_at_existing_boundary", "resume_physics", "command21"]
    assert value._next_sequence == 22 and not value._token_boundary
    assert not value._recovery and not value._paused and value._running


def test_unknown_failure_does_not_enter_special_resume(monkeypatch):
    seen = []
    monkeypatch.setattr(DeliverySession, "resume", lambda self: seen.append("original"))
    value = object.__new__(repair.session_type())
    value._token_boundary = False
    value.resume()
    assert seen == ["original"]


def test_retry_error_never_resumes_physics_or_opens_a_command():
    Session = repair.session_type()
    value = object.__new__(Session)
    value._token_boundary, value._recovery, value._paused = True, True, True
    value._cycle_lock, value._open, value.period_s = threading.RLock(), None, 1.
    value._check = lambda: None
    value.worker = SimpleNamespace(observe=lambda: object(), resume=lambda **k: pytest.fail("unsafe resume"))
    done = threading.Event()
    done.set()
    value._submit = lambda obs: setattr(value, "_job", {"done": done, "error": "different fault"})
    value._begin = lambda obs: pytest.fail("must not issue command")
    with pytest.raises(Exception, match="retry failed"):
        value.resume()


def test_threaded_protocol_recovers_actual_overflow_without_repeating_accepted_command():
    from test_picar_control import ProtocolWorker, until
    from numerical_experiment.picar.runtime import ModelAccess
    from src.robotics import Control

    Session = repair.session_type()

    def overflow(observation, version):
        raise ValueError("role context exceeds max_tokens; no silent truncation")

    kwargs = {"before_submit": lambda session, observation: observation,
              "receipt_callback": lambda session: None}
    with ProtocolWorker() as worker:
        with Session(worker, ModelAccess(), infer=overflow, **kwargs) as failed:
            failed.start(seed=81)
            until(lambda: failed._failure is not None)
            worker.pause()
            old = failed.next_interval(timeout=1.)
            saved = failed.snapshot()
    assert old.command.sequence_id == 0 and saved["failure"] == repair.OVERFLOW
    assert repair.recovery_boundary(saved)
    original = copy.deepcopy(saved)
    with ProtocolWorker() as worker:
        with Session(worker, ModelAccess(), infer=lambda obs, version: Control(drive_mps=.1), **kwargs) as current:
            current.restore(saved)
            current.resume()
            new = current.next_interval(timeout=2.)
            assert new.index == saved["index"]
            assert new.command.sequence_id == saved["next_sequence"]
            assert new.action is not None and new.fallback_reason is None
            assert all(command.sequence_id > old.command.sequence_id for command in worker.command_calls)
    assert saved == original
