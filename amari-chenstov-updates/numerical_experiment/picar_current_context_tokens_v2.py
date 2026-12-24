"""Role-scoped learner token allowance; frozen evaluator remains at 2048."""

import argparse
import ast
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from types import FunctionType

from numerical_experiment import picar_current_context_tokens as previous
from numerical_experiment import picar_current_context_budget as budget


VERSION = "plan19-fix12-current-tokens4096-v2"
MAX_TOKENS = 4096
PREVIOUS_SHA256 = "7c888b31252118cb014b6e1ff4cb1557f027fa8dc8e219afd74086b952a026fd"
PROTOCOL_DIRECTORY = "reporting/tokens4096-v2"
AUDIT_DIRECTORY = "diagnostics/tokens4096-v2"


@contextmanager
def learner_allowance(base):
    with base._lock:
        before = base.max_tokens
        base.max_tokens = MAX_TOKENS
        try:
            yield
        finally:
            base.max_tokens = before


def scoped_encoder_type(parent):
    class ScopedEncoder(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.provenance["input_token_allowance"] = {
                "version": VERSION, "learner": MAX_TOKENS, "frozen_roles": 2048,
                "truncation": False, "synchronization": "shared_model_lock"}

        def forward(self, batch, *, role="learner"):
            if role != "learner":
                return super().forward(batch, role=role)
            with learner_allowance(self.base):
                return super().forward(batch, role=role)

        def row(self, history):
            with learner_allowance(self.base):
                return super().row(history)

    return ScopedEncoder


def runner_source(source):
    counts = {"base_tokens": 0, "scope": 0}

    class Scope(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "load_qwen_model":
                keyword = next(k for k in node.keywords if k.arg == "max_tokens")
                if not isinstance(keyword.value, ast.Constant) or keyword.value.value != MAX_TOKENS:
                    raise ValueError("unexpected previous token wrapper")
                keyword.value = ast.copy_location(ast.Constant(2048), keyword.value)
                counts["base_tokens"] += 1
            return node

        def visit_ImportFrom(self, node):
            if node.level == 1 and node.module == "encoder" and [n.name for n in node.names] == ["CurrentContextEncoder"]:
                counts["scope"] += 1
                return [node, ast.parse("CurrentContextEncoder = scoped_encoder_type(CurrentContextEncoder)").body[0]]
            return node

    tree = Scope().visit(ast.parse(previous.runner_source(source)))
    if counts != {"base_tokens": 1, "scope": 1}:
        raise ValueError("frozen role-scope structure changed: " + str(counts))
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def verify_allowance(model, root, check):
    # Reuse the exact frozen V1 acceptance algorithm in an isolated namespace;
    # only its producer/version/destination metadata changes. V1 stays immutable.
    namespace = {**previous.__dict__, "VERSION": VERSION, "AUDIT_DIRECTORY": AUDIT_DIRECTORY,
                 "__file__": __file__}
    audit = FunctionType(previous.verify_allowance.__code__, namespace,
                         previous.verify_allowance.__name__)
    if model.encoder.base.max_tokens != 2048:
        raise ValueError("frozen evaluator allowance must remain 2048 outside learner scope")
    with learner_allowance(model.encoder.base):
        return audit(model, root, check)


def build_runner(campaign):
    source = runner_source(inspect.getsource(campaign.run))
    namespace = {**campaign.__dict__, "fresh_budget": budget.fresh_budget,
                 "trajectory_type": previous.trajectory_type, "verify_allowance": verify_allowance,
                 "scoped_encoder_type": scoped_encoder_type}
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def resume(root, *, offline=False, clear_stop=False, support_seconds=0.):
    began = time.monotonic()
    from numerical_experiment.picar_current_context import campaign
    from numerical_experiment.picar_current_context.config import fingerprints
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar_timely_finish import _publish

    root = Path(root).resolve()
    if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != PREVIOUS_SHA256:
        raise ValueError("frozen V1 recovery/acceptance helper changed")
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("invalid support charge")
    if (root / "orchestration/COMPLETED").exists():
        receipt(root / "orchestration")
        result = json.loads((root / "orchestration/summary.json").read_text())
        if result.get("assessment_replicas") != 2:
            raise ValueError("both paired replicas are required")
        return result
    config = json.loads((root / "orchestration/config.json").read_text())
    progress = json.loads((root / "progress.json").read_text())
    if config.get("version") != campaign.VERSION or fingerprints() != config["sources"]:
        raise ValueError("frozen scientific sources changed")
    prior = json.loads((root / budget.PROTOCOL_DIRECTORY / "protocol.json").read_text())
    if (prior.get("version") != budget.VERSION or prior.get("absolute_ceiling_hours") != 30.
            or prior.get("required_assessment_replicas") != 2 or prior.get("one_replica_fallback") is not False
            or prior.get("wrapper_sha256") != hashlib.sha256(Path(budget.__file__).read_bytes()).hexdigest()
            or prior.get("original_config_sha256") != hashlib.sha256((root / "orchestration/config.json").read_bytes()).hexdigest()):
        raise ValueError("requires unchanged two-replica 30-hour authorization")
    if ((root / "STOP").exists() or progress.get("status") == "paused") and not clear_stop:
        raise ValueError("explicit --clear-stop required")
    charged = progress.get("charged_seconds")
    if not isinstance(charged, (int, float)) or not math.isfinite(charged) or not 0 <= charged < 29*3600:
        raise ValueError("invalid or exhausted active-time ledger")
    runner, source = build_runner(campaign)
    payload = Path(__file__).read_bytes()
    note = {"schema_version": 1, "version": VERSION, "approved_on": "2026-12-08",
        "scientific_version": campaign.VERSION, "supersedes": previous.VERSION,
        "learner_max_tokens": MAX_TOKENS, "frozen_evaluator_max_tokens": 2048,
        "input_truncation": False, "absolute_ceiling_hours": 30., "required_assessment_replicas": 2,
        "previous_helper_sha256": PREVIOUS_SHA256,
        "wrapper_sha256": hashlib.sha256(payload).hexdigest(),
        "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}
    directory = root / PROTOCOL_DIRECTORY
    _publish(directory / "producer.py", payload)
    _publish(directory / "runner.py", source.encode())
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2)+"\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    return runner(root, resume=True, offline=offline,
        support_seconds=max(support_seconds, progress.get("support_seconds", 0.)) + time.monotonic()-began)


def main():
    from numerical_experiment.picar_current_context.config import OUTPUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.)
    args = parser.parse_args()
    print(json.dumps(resume(args.root, offline=args.offline, clear_stop=args.clear_stop,
                            support_seconds=args.support_seconds)), flush=True)


if __name__ == "__main__":
    main()
