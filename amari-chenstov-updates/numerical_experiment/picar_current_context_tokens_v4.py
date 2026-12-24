"""Retry overflow with role-scoped tokens and the current saved advice decision."""

import argparse
import hashlib
from pathlib import Path
from types import FunctionType

from numerical_experiment import picar_current_context_tokens as recovery
from numerical_experiment import picar_current_context_tokens_v2 as encoding
from numerical_experiment import picar_current_context_tokens_v3 as previous


VERSION = "plan19-fix12-current-tokens4096-v4"
PROTOCOL_DIRECTORY = "reporting/tokens4096-v4"
PREVIOUS_SHA256 = "27948a8b236053d604bfac84ccfdab352184f69bf83be7c7823a4e76f08d2a45"


def trajectory_type(base):
    parent = recovery.trajectory_type(base)

    class RecoveryAdviceTrajectory(parent):
        def make_session(self, worker, access, infer, before_submit):
            session = super().make_session(worker, access, infer, before_submit)
            self._token_recovery_session = session
            return session

        def _advance_coach(self, worker, history, **kwargs):
            session = getattr(self, "_token_recovery_session", None)
            now = worker.diagnostics()["simulator_time_s"]
            if (getattr(session, "_token_boundary", False) and not kwargs.get("terminal", False)
                    and now == self.coach._last_now):
                context = self.coach.policy_context(now, scheduled_expiry=True)
                identities = [{k: cue[k] for k in ("instruction_id", "text", "available_at_s")}
                    for window in self.coach.windows for cue in window["instructions"]]
                history.update(context["instructions"], context["statuses"], instruction_ids=identities)
                receipt = self.s.setdefault("context_token_recovery", {})
                receipt["reused_advice_submissions"] = receipt.get("reused_advice_submissions", 0)+1
                return
            return super()._advance_coach(worker, history, **kwargs)

    return RecoveryAdviceTrajectory


def build_runner(campaign):
    original, source = encoding.build_runner(campaign)
    namespace = {**original.__globals__, "trajectory_type": trajectory_type}
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def resume(root, *, offline=False, clear_stop=False):
    if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != PREVIOUS_SHA256:
        raise ValueError("frozen recovery launcher changed")
    # Reuse the recorded preflight/publication/accounting code without changing
    # its source or globals. The new producer and recovery factory are explicit.
    namespace = {**previous.__dict__, "VERSION": VERSION, "PROTOCOL_DIRECTORY": PROTOCOL_DIRECTORY,
                 "__file__": __file__, "build_runner": build_runner}
    runner = FunctionType(previous.resume.__code__, namespace, previous.resume.__name__,
                          previous.resume.__defaults__, previous.resume.__closure__)
    runner.__kwdefaults__ = dict(previous.resume.__kwdefaults__)
    return runner(root, offline=offline, clear_stop=clear_stop)


def main():
    import json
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
