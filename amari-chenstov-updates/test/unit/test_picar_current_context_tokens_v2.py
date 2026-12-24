import ast
import hashlib
import inspect
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from numerical_experiment import picar_current_context_tokens as previous
from numerical_experiment import picar_current_context_tokens_v2 as repair
from numerical_experiment.picar_current_context import campaign


class Encoder:
    def __init__(self, base):
        self.base, self.provenance = base, {}

    def forward(self, value, *, role="learner"):
        with self.base._lock:
            if value == "fail":
                raise ValueError("example failure")
            return self.base.max_tokens, value, role

    def row(self, value):
        with self.base._lock:
            return self.base.max_tokens, value


def test_learner_only_scope_restores_evaluator_allowance_even_after_error():
    base = SimpleNamespace(_lock=threading.RLock(), max_tokens=2048)
    encoder = repair.scoped_encoder_type(Encoder)(base)
    assert encoder.forward("same input") == (4096, "same input", "learner")
    assert base.max_tokens == 2048
    assert encoder.forward("same input", role="evaluator") == (2048, "same input", "evaluator")
    assert encoder.row("same history") == (4096, "same history")
    assert base.max_tokens == 2048
    with pytest.raises(ValueError, match="example failure"):
        encoder.forward("fail")
    assert base.max_tokens == 2048
    assert encoder.provenance["input_token_allowance"]["frozen_roles"] == 2048


def test_evaluator_cannot_observe_temporary_learner_allowance():
    base = SimpleNamespace(_lock=threading.RLock(), max_tokens=2048)
    ready, attempted = threading.Event(), threading.Event()
    results = []

    def evaluator():
        ready.wait(1.)
        attempted.set()
        with base._lock:
            results.append(base.max_tokens)

    worker = threading.Thread(target=evaluator)
    worker.start()
    with repair.learner_allowance(base):
        ready.set()
        assert attempted.wait(1.) and results == []
        assert base.max_tokens == 4096
    worker.join(1.)
    assert not worker.is_alive() and results == [2048]


def test_only_role_scope_and_base_guard_differ_from_frozen_v1_runner():
    source = inspect.getsource(campaign.run)
    tree = ast.parse(repair.runner_source(source))

    class Undo(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "load_qwen_model":
                next(k for k in node.keywords if k.arg == "max_tokens").value = ast.Constant(4096)
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "scoped_encoder_type":
                return None
            return self.generic_visit(node)

    assert ast.dump(Undo().visit(tree), include_attributes=False) == ast.dump(
        ast.parse(previous.runner_source(source)), include_attributes=False)
    runner, _ = repair.build_runner(campaign)
    assert runner.__globals__["trajectory_type"] is previous.trajectory_type
    assert hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() == repair.PREVIOUS_SHA256
