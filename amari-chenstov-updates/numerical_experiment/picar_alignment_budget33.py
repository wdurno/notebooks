"""Resume frozen Fix10 under the separately authorized 33-hour total budget."""

import argparse
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

from numerical_experiment.picar_timely_finish import _publish


VERSION = "plan19-fix10-budget33-v1"
MAX_HOURS = 33.
CLOSING_HOURS = 32.25
PREPARATION_HOURS = 28.75


def runner_source(source):
    """Change only two stop comparisons and the non-authoritative budget display."""
    counts = {"closing": 0, "preparation": 0, "progress": 0}

    class Budget(ast.NodeTransformer):
        def visit_Compare(self, node):
            self.generic_visit(node)
            if (isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Name)
                    and node.left.func.id == "elapsed" and not node.left.args and not node.left.keywords
                    and len(node.ops) == 1 and isinstance(node.ops[0], ast.GtE)
                    and len(node.comparators) == 1 and isinstance(node.comparators[0], ast.BinOp)):
                value = node.comparators[0]
                if (isinstance(value.op, ast.Mult) and isinstance(value.left, ast.Constant)
                        and isinstance(value.right, ast.Constant) and value.right.value == 3600):
                    for name, old, new in (("closing", 17.25, CLOSING_HOURS),
                                           ("preparation", 13.75, PREPARATION_HOURS)):
                        if value.left.value == old:
                            value.left = ast.copy_location(ast.Constant(new), value.left)
                            counts[name] += 1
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

    tree = Budget().visit(ast.parse(source))
    if counts != {"closing": 1, "preparation": 1, "progress": 1}:
        raise ValueError("frozen campaign budget structure changed: " + str(counts))
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def build_runner(campaign):
    source = runner_source(inspect.getsource(campaign.run))
    namespace = dict(campaign.__dict__)
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def resume(root, *, offline=False, clear_stop=False, support_seconds=0.):
    began = time.monotonic()
    from numerical_experiment.picar_alignment_coverage import campaign
    from numerical_experiment.picar_alignment_coverage.config import fingerprints

    root = Path(root).resolve()
    if (root / "orchestration/COMPLETED").exists():
        return json.loads((root / "orchestration/summary.json").read_text())
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support seconds must be finite and nonnegative")
    config = json.loads((root / "orchestration/config.json").read_text())
    progress = json.loads((root / "progress.json").read_text())
    protocol = config.get("protocol", {})
    expected = {"max_hours": 18., "usable": 4112, "training_minimum": 3228,
                "hidden_size": 128, "ewc_rank": 64, "online_intervals": 1024,
                "streams": 1, "scales": [1, 2, 4], "context_length": 4}
    if config.get("version") != campaign.VERSION or any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError("budget extension requires the unchanged authorized Fix10 scope")
    if fingerprints() != config["sources"]:
        raise ValueError("frozen scientific sources changed")
    if (root / "STOP").exists() or progress.get("status") == "paused":
        if not clear_stop:
            raise ValueError("explicit --clear-stop is required after a user pause")
    if progress["charged_seconds"] >= CLOSING_HOURS * 3600:
        raise ValueError("approved closing reserve has been reached")
    runner, source = build_runner(campaign)
    payload = Path(__file__).read_bytes()
    note = {"schema_version": 1, "version": VERSION, "approved_on": "2026-12-04",
            "scientific_version": campaign.VERSION, "original_ceiling_hours": 18.,
            "previous_ceiling_hours": 30., "supersedes": "plan19-fix10-budget30-v1",
            "absolute_ceiling_hours": MAX_HOURS, "scientific_hard_stop_hours": CLOSING_HOURS,
            "preparation_hard_stop_hours": PREPARATION_HOURS,
            "protected_online_hours": 3.5, "closeout_reserve_hours": .75,
            "performance_repair": "deferred", "scope": "unchanged Fix10; no additional arms or data targets",
            "original_campaign_sha256": config["sources"]["numerical_experiment/picar_alignment_coverage/campaign.py"],
            "wrapper_sha256": hashlib.sha256(payload).hexdigest(),
            "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}
    directory = root / "reporting/budget-extension-v2"
    _publish(directory / "producer.py", payload)
    _publish(directory / "runner.py", source.encode())
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2) + "\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    return runner(root, resume=True, offline=offline,
                  support_seconds=max(support_seconds, progress.get("support_seconds", 0.))
                  + time.monotonic() - began)


def main():
    from numerical_experiment.picar_alignment_coverage.config import OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    parser.add_argument("--support-seconds", type=float, default=0.)
    args = parser.parse_args()
    print(json.dumps(resume(args.root, offline=args.offline, clear_stop=args.clear_stop,
                            support_seconds=args.support_seconds), sort_keys=True))


if __name__ == "__main__":
    main()
