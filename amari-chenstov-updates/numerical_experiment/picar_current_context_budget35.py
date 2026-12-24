"""Continue the unchanged V4 experiment with 35 cumulative active hours."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import time

from numerical_experiment import picar_current_context_budget as original_budget
from numerical_experiment import picar_current_context_tokens_v4 as previous


VERSION = "plan19-fix12-current-budget35-two-replicas-v1"
MAX_HOURS = 35.
CLOSING_HOURS = 34.
PROTOCOL_DIRECTORY = "reporting/budget35-two-replicas-v1"
PREVIOUS_SHA256 = "305069bd138d1128ccbfd964b211d97f15b052297ad6acbe5ec3958b98bc71d7"


def runner_source(source):
    """Change only the V4 closing clock, progress ceiling and allocation clock."""
    counts = {"closing": 0, "progress": 0, "allocation": 0}

    class Budget(ast.NodeTransformer):
        def visit_Compare(self, node):
            self.generic_visit(node)
            expected = ast.parse("elapsed() >= 29.0*3600", mode="eval").body
            if ast.dump(node, include_attributes=False) == ast.dump(expected, include_attributes=False):
                node.comparators[0] = ast.copy_location(
                    ast.parse(f"{CLOSING_HOURS}*3600", mode="eval").body, node.comparators[0])
                counts["closing"] += 1
            return node

        def visit_Dict(self, node):
            self.generic_visit(node)
            keys = {key.value: i for i, key in enumerate(node.keys) if isinstance(key, ast.Constant)}
            if {"stage", "status", "charged_seconds", "max_hours"} <= keys.keys():
                index = keys["max_hours"]
                if not isinstance(node.values[index], ast.Constant) or node.values[index].value != 30.:
                    raise ValueError("unexpected V4 budget display")
                node.values[index] = ast.copy_location(ast.Constant(MAX_HOURS), node.values[index])
                counts["progress"] += 1
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "fresh_budget":
                expected = ast.parse("30.0-elapsed()/3600-1.", mode="eval").body
                if (len(node.args) != 5 or node.keywords or ast.dump(node.args[-1], include_attributes=False)
                        != ast.dump(expected, include_attributes=False)):
                    raise ValueError("unexpected V4 allocation clock")
                node.args[-1] = ast.copy_location(
                    ast.parse(f"{MAX_HOURS}-elapsed()/3600-1.", mode="eval").body, node.args[-1])
                counts["allocation"] += 1
            return node

    tree = Budget().visit(ast.parse(source))
    if counts != {"closing": 1, "progress": 1, "allocation": 1}:
        raise ValueError("V4 budget structure changed: " + str(counts))
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def fresh_budget(reference, off, fd, baseline, available_hours):
    result = original_budget.fresh_budget(reference, off, fd, baseline, available_hours)
    return {**result, "operational_budget_version": VERSION}


def build_runner(campaign):
    original, source = previous.build_runner(campaign)
    source = runner_source(source)
    namespace = {**original.__globals__, "fresh_budget": fresh_budget}
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def resume(root, *, offline=False, clear_stop=False, support_seconds=0.):
    began = time.monotonic()
    from numerical_experiment.picar_current_context import campaign
    from numerical_experiment.picar_current_context.config import fingerprints
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar_timely_finish import _publish

    root = Path(root).resolve()
    helpers = ((previous, PREVIOUS_SHA256),
               (previous.previous, previous.PREVIOUS_SHA256),
               (previous.encoding, previous.previous.PREVIOUS_SHA256),
               (previous.recovery, previous.encoding.PREVIOUS_SHA256))
    for module, expected in helpers:
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError("frozen V4/token helper changed")
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("invalid support charge")
    if (root / "orchestration/COMPLETED").exists():
        receipt(root / "orchestration")
        result = json.loads((root / "orchestration/summary.json").read_text())
        if result.get("assessment_replicas") != 2:
            raise ValueError("both paired replicas are required")
        return result
    config_path = root / "orchestration/config.json"
    config = json.loads(config_path.read_text())
    progress = json.loads((root / "progress.json").read_text())
    if config.get("version") != campaign.VERSION or fingerprints() != config["sources"]:
        raise ValueError("frozen scientific sources changed")
    old = json.loads((root / original_budget.PROTOCOL_DIRECTORY / "protocol.json").read_text())
    if (old.get("version") != original_budget.VERSION or old.get("absolute_ceiling_hours") != 30.
            or old.get("required_assessment_replicas") != 2 or old.get("one_replica_fallback") is not False
            or old.get("wrapper_sha256") != hashlib.sha256(Path(original_budget.__file__).read_bytes()).hexdigest()
            or old.get("original_config_sha256") != hashlib.sha256(config_path.read_bytes()).hexdigest()):
        raise ValueError("requires unchanged two-replica 30-hour authorization")
    _, old_source = previous.build_runner(campaign)
    v4 = json.loads((root / previous.PROTOCOL_DIRECTORY / "protocol.json").read_text())
    if (v4.get("version") != previous.VERSION or v4.get("wrapper_sha256") != PREVIOUS_SHA256
            or v4.get("runner_sha256") != hashlib.sha256(old_source.encode()).hexdigest()):
        raise ValueError("requires unchanged V4 runner receipt")
    if ((root / "STOP").exists() or progress.get("status") == "paused") and not clear_stop:
        raise ValueError("explicit --clear-stop required")
    charged = progress.get("charged_seconds")
    if (not isinstance(charged, (int, float)) or not math.isfinite(charged)
            or not 0 <= charged < CLOSING_HOURS*3600):
        raise ValueError("invalid or exhausted active-time ledger")
    prior_support = progress.get("support_seconds", 0.)
    if not isinstance(prior_support, (int, float)) or not math.isfinite(prior_support) or prior_support < 0:
        raise ValueError("invalid saved support charge")
    runner, source = build_runner(campaign)
    payload = Path(__file__).read_bytes()
    note = {"schema_version": 1, "version": VERSION, "approved_on": "2026-12-09",
        "scientific_version": campaign.VERSION, "supersedes": original_budget.VERSION,
        "original_ceiling_hours": 24., "previous_ceiling_hours": 30.,
        "absolute_ceiling_hours": MAX_HOURS, "scientific_hard_stop_hours": CLOSING_HOURS,
        "closeout_reserve_hours": 1., "required_assessment_replicas": 2, "one_replica_fallback": False,
        "numerical_runner_version": previous.VERSION, "previous_wrapper_sha256": PREVIOUS_SHA256,
        "original_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(payload).hexdigest(),
        "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}
    directory = root / PROTOCOL_DIRECTORY
    _publish(directory / "producer.py", payload)
    _publish(directory / "runner.py", source.encode())
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2)+"\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    return runner(root, resume=True, offline=offline,
        support_seconds=max(support_seconds, prior_support)+time.monotonic()-began)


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
