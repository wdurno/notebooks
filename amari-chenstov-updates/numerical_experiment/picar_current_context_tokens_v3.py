"""Continue role-scoped token repair, replaying saved advice at its recovery clock."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from numerical_experiment import picar_current_context_tokens as recovery
from numerical_experiment import picar_current_context_tokens_v2 as previous
from numerical_experiment import picar_current_context_budget as budget


VERSION = "plan19-fix12-current-tokens4096-v3"
PREVIOUS_SHA256 = "57225592ad10ff23592470fd56f0356f5a2702d519c46bf0587a6cf5674ddae4"
PROTOCOL_DIRECTORY = "reporting/tokens4096-v3"


def trajectory_type(base):
    parent = recovery.trajectory_type(base)

    class SavedAdviceTrajectory(parent):
        def make_session(self, worker, access, infer, before_submit):
            saved = self.s.get("session")
            self._recovered_coach_clock = (self.coach._last_now if saved is not None
                and recovery.recovery_boundary(saved) else None)
            return super().make_session(worker, access, infer, before_submit)

        def _advance_coach(self, worker, history, **kwargs):
            boundary = getattr(self, "_recovered_coach_clock", None)
            now = worker.diagnostics()["simulator_time_s"]
            if boundary is not None and not kwargs.get("terminal", False) and now == boundary:
                # This advice gate was already drawn before the failed prefill.
                # Restore its public context, not another random draw or proposal.
                context = self.coach.policy_context(now, scheduled_expiry=True)
                identities = [{k: cue[k] for k in ("instruction_id", "text", "available_at_s")}
                    for window in self.coach.windows for cue in window["instructions"]]
                history.update(context["instructions"], context["statuses"], instruction_ids=identities)
                receipt = self.s.setdefault("context_token_recovery", {})
                receipt["reused_advice_submissions"] = receipt.get("reused_advice_submissions", 0)+1
                return
            return super()._advance_coach(worker, history, **kwargs)

    return SavedAdviceTrajectory


def build_runner(campaign):
    original, source = previous.build_runner(campaign)
    namespace = {**original.__globals__, "trajectory_type": trajectory_type}
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def resume(root, *, offline=False, clear_stop=False):
    began = time.monotonic()
    from numerical_experiment.picar_current_context import campaign
    from numerical_experiment.picar_current_context.config import fingerprints
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar_timely_finish import _publish

    root = Path(root).resolve()
    if (hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != PREVIOUS_SHA256
            or hashlib.sha256(Path(recovery.__file__).read_bytes()).hexdigest() != previous.PREVIOUS_SHA256):
        raise ValueError("frozen token-repair helpers changed")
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
        "learner_max_tokens": 4096, "frozen_evaluator_max_tokens": 2048,
        "input_truncation": False, "absolute_ceiling_hours": 30., "required_assessment_replicas": 2,
        "saved_advice_reused_without_redraw": True, "acceptance_version": previous.VERSION,
        "previous_helper_sha256": PREVIOUS_SHA256, "recovery_helper_sha256": previous.PREVIOUS_SHA256,
        "wrapper_sha256": hashlib.sha256(payload).hexdigest(),
        "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}
    directory = root / PROTOCOL_DIRECTORY
    _publish(directory / "producer.py", payload)
    _publish(directory / "runner.py", source.encode())
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2)+"\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    return runner(root, resume=True, offline=offline,
                  support_seconds=progress.get("support_seconds", 0.)+time.monotonic()-began)


def main():
    from numerical_experiment.picar_current_context.config import OUTPUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--clear-stop", action="store_true")
    args = parser.parse_args()
    print(json.dumps(resume(args.root, offline=args.offline, clear_stop=args.clear_stop)), flush=True)


if __name__ == "__main__":
    main()
