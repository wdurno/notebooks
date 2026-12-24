"""Resume current-context Fix12 with 30 active hours and two fresh paired seeds."""

import argparse
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import time


VERSION = "plan19-fix12-current-budget30-two-replicas-v1"
MAX_HOURS = 30.
CLOSING_HOURS = 29.
REPLICAS = 2
PROTOCOL_DIRECTORY = "reporting/budget30-two-replicas-v1"


def runner_source(source):
    """Keep frozen identities; change only the stop, display and allocation clock."""
    counts = {"closing": 0, "progress": 0, "allocation": 0}

    class Budget(ast.NodeTransformer):
        def visit_Compare(self, node):
            self.generic_visit(node)
            if ast.dump(node, include_attributes=False) == ast.dump(
                    ast.parse("elapsed() >= (MAX_HOURS-1)*3600", mode="eval").body,
                    include_attributes=False):
                node.comparators[0] = ast.copy_location(
                    ast.parse(f"{CLOSING_HOURS}*3600", mode="eval").body,
                    node.comparators[0])
                counts["closing"] += 1
            return node

        def visit_Dict(self, node):
            self.generic_visit(node)
            keys = {key.value: i for i, key in enumerate(node.keys) if isinstance(key, ast.Constant)}
            if {"stage", "status", "charged_seconds", "max_hours"} <= keys.keys():
                index = keys["max_hours"]
                if not isinstance(node.values[index], ast.Name) or node.values[index].id != "MAX_HOURS":
                    raise ValueError("unexpected frozen budget-display expression")
                node.values[index] = ast.copy_location(ast.Constant(MAX_HOURS), node.values[index])
                counts["progress"] += 1
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "fresh_budget":
                expected = ast.parse("MAX_HOURS-elapsed()/3600-1.", mode="eval").body
                if (len(node.args) != 5 or node.keywords or ast.dump(node.args[-1], include_attributes=False)
                        != ast.dump(expected, include_attributes=False)):
                    raise ValueError("unexpected frozen allocation-clock expression")
                node.args[-1] = ast.copy_location(
                    ast.parse(f"{MAX_HOURS}-elapsed()/3600-1.", mode="eval").body, node.args[-1])
                counts["allocation"] += 1
            return node

    tree = Budget().visit(ast.parse(source))
    if counts != {"closing": 1, "progress": 1, "allocation": 1}:
        raise ValueError("frozen campaign budget structure changed: " + str(counts))
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def fresh_budget(reference, off, fd, baseline, available_hours):
    """Use the original measured-cost guard, but never downgrade to one seed."""
    from numerical_experiment.picar_action_delivery.campaign import fresh_budget as original

    result = original(reference, off, fd, baseline, available_hours)
    if result["assessment_replicas"] != REPLICAS:
        raise TimeoutError("insufficient forecast budget for the two required R/O/F seeds; no one-seed fallback")
    return {**result, "required_assessment_replicas": REPLICAS,
            "operational_budget_version": VERSION}


def build_runner(campaign):
    source = runner_source(inspect.getsource(campaign.run))
    namespace = {**campaign.__dict__, "fresh_budget": fresh_budget}
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def resume(root, *, offline=False, clear_stop=False, support_seconds=0.):
    began = time.monotonic()
    from numerical_experiment.picar_current_context import campaign
    from numerical_experiment.picar_current_context.config import fingerprints
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar_timely_finish import _publish

    root = Path(root).resolve()
    if (root / "orchestration/COMPLETED").exists():
        receipt(root / "orchestration")
        result = json.loads((root / "orchestration/summary.json").read_text())
        if result.get("assessment_replicas") != REPLICAS:
            raise ValueError("completed campaign does not contain two fresh paired seeds")
        return result
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support seconds must be finite and nonnegative")
    config = json.loads((root / "orchestration/config.json").read_text())
    progress = json.loads((root / "progress.json").read_text())
    protocol = config.get("protocol", {})
    expected = {"max_hours": 24., "total": 1024, "initial_train_count": 3361,
                "initial_validation_count": 751, "assessment_replicas": REPLICAS,
                "representation": "four_visual_frames_shared_current_context",
                "lstm_state": "reconstructed_four_frame_window", "readiness_episodes": 24,
                "p95_limit_seconds": .95, "old_weight_reevaluation": False,
                "development_conditions": ["R", "A1", "A2", "H1", "H2"]}
    if config.get("version") != campaign.VERSION or any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError("budget extension requires the unchanged authorized current-context scope")
    if fingerprints() != config["sources"]:
        raise ValueError("frozen scientific sources changed")
    if ((root / "STOP").exists() or progress.get("status") == "paused") and not clear_stop:
        raise ValueError("explicit --clear-stop is required after a user pause")
    charged = progress.get("charged_seconds")
    if not isinstance(charged, (float, int)) or not math.isfinite(charged) or charged < 0:
        raise ValueError("invalid cumulative active-time ledger")
    if charged >= CLOSING_HOURS*3600:
        raise ValueError("approved closing reserve has been reached")
    runner, source = build_runner(campaign)
    payload = Path(__file__).read_bytes()
    note = {"schema_version": 1, "version": VERSION, "approved_on": "2026-12-07",
            "scientific_version": campaign.VERSION, "original_ceiling_hours": 24.,
            "absolute_ceiling_hours": MAX_HOURS, "scientific_hard_stop_hours": CLOSING_HOURS,
            "closeout_reserve_hours": 1., "required_assessment_replicas": REPLICAS,
            "one_replica_fallback": False,
            "scope": "same initialization, development, R/O/F conditions and two fresh paired seeds",
            "original_campaign_sha256": config["sources"]["numerical_experiment/picar_current_context/campaign.py"],
            "original_config_sha256": hashlib.sha256((root / "orchestration/config.json").read_bytes()).hexdigest(),
            "wrapper_sha256": hashlib.sha256(payload).hexdigest(),
            "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}
    directory = root / PROTOCOL_DIRECTORY
    _publish(directory / "producer.py", payload)
    _publish(directory / "runner.py", source.encode())
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2) + "\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    return runner(root, resume=True, offline=offline,
                  support_seconds=max(support_seconds, progress.get("support_seconds", 0.))
                  + time.monotonic() - began)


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
                            support_seconds=args.support_seconds), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
