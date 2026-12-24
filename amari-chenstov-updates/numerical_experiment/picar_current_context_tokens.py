"""Versioned, nontruncating 4096-token continuation of the frozen Fix12 study."""

import argparse
import ast
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import threading
import time

from numerical_experiment import picar_current_context_budget as budget


VERSION = "plan19-fix12-current-tokens4096-v1"
MAX_TOKENS = 4096
SOURCE_UNIT = "trajectory-cd2d3b8ecf9b"
SOURCE_COMMIT = "3731fc8d2dc6418a895a73c6d27e2798"
SOURCE_MANIFEST = {"bytes": 1249, "sha256": "c8175dd52129f8fef3c9004a562cb89b4782eb95a54a8309c71609062a96e9c4"}
OVERFLOW = "ControlSessionError: inference failed: ValueError: role context exceeds max_tokens; no silent truncation"
PROTOCOL_DIRECTORY = "reporting/tokens4096-v1"
AUDIT_DIRECTORY = "diagnostics/tokens4096-v1"


def recovery_boundary(state):
    """Only a fully harvested, uncommanded boundary of this exact error is retryable."""
    if state.get("failure") != OVERFLOW:
        return False
    if (state.get("open") is not None or state.get("prediction") is not None
            or state.get("pending_command") is not None or state.get("pending")
            or state.get("terminal") or state["worker"]["backend"]["highwater"] + 1
            != state["next_sequence"]):
        raise ValueError("token-overflow recovery requires a reconciled, fully harvested boundary")
    return True


def session_type():
    from numerical_experiment.picar_action_delivery.session import DeliverySession
    from numerical_experiment.picar.control import ControlSessionError

    class TokenSession(DeliverySession):
        def restore(self, state):
            self._token_boundary = recovery_boundary(state)
            if self._token_boundary:
                state = copy.deepcopy(state)
                state["failure"] = None
            return super().restore(state)

        def resume(self):
            if not getattr(self, "_token_boundary", False):
                return super().resume()
            # All prior intervals have been harvested. Re-infer at the current
            # physical boundary while physics is paused; never repeat a receipt.
            with self._cycle_lock:
                self._check()
                if not self._recovery or not self._paused or self._open is not None:
                    raise ControlSessionError("invalid token-overflow recovery boundary")
                observation = self.worker.observe()
                self._deadline = time.monotonic() + self.period_s
                self._submit(observation)
                job = self._job
                if job is None or not job["done"].wait(120.):
                    raise ControlSessionError("token-overflow retry did not complete")
                if job["error"]:
                    raise ControlSessionError("token-overflow retry failed: " + job["error"])
                self.worker.resume(training=self._training)
                self._begin(observation)
                self._paused, self._recovery, self._running = False, False, True
                self._frozen_at = None
                self._stop.clear()
                self._token_boundary = False
                self._control_thread = threading.Thread(target=self._control_loop, daemon=True,
                                                         name="picar-control-clock")
                self._control_thread.start()

    return TokenSession


def trajectory_type(base):
    Session = session_type()

    class TokenTrajectory(base):
        def make_session(self, worker, access, infer, before_submit):
            saved = self.s.get("session")
            if saved is not None and recovery_boundary(saved):
                if len(self.s["current"]["rows"]) != saved["index"]:
                    raise ValueError("harvested interval count differs from saved observation count")
                self.s.setdefault("context_token_recovery", {
                    "version": VERSION, "source_commit": SOURCE_COMMIT,
                    "n": self.s["n"], "next_sequence": saved["next_sequence"],
                    "replayed_accepted_actions": 0, "discarded_observations": 0})

            def record(session):
                opened = session._open
                if opened and opened["action"] is not None:
                    action = opened["action"]
                    self.coach.record_action(opened["receipt"], generated_at_s=action["generated_at_s"],
                        decision_time_s=float(action["causal"]["decision_time"][0, -1]),
                        exposed_instruction_ids=action["instruction_ids"],
                        source="teacher" if self.collection else "student")

            return Session(worker, access, infer=infer, pending_capacity=512, own_worker=True,
                           before_submit=before_submit, receipt_callback=record, encoder=self.model.encoder)

    return TokenTrajectory


def runner_source(source):
    counts = {"tokens": 0, "trajectory": 0, "audit": 0}

    class Tokens(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "load_qwen_model":
                keyword = next((k for k in node.keywords if k.arg == "max_tokens"), None)
                if keyword is None or not isinstance(keyword.value, ast.Constant) or keyword.value.value != 2048:
                    raise ValueError("unexpected frozen input-token allowance")
                keyword.value = ast.copy_location(ast.Constant(MAX_TOKENS), keyword.value)
                counts["tokens"] += 1
            return node

        def visit_ImportFrom(self, node):
            if (node.module == "numerical_experiment.picar_action_delivery.trajectory"
                    and [n.name for n in node.names] == ["DeliveryTrajectory"]):
                counts["trajectory"] += 1
                return [node, ast.parse("DeliveryTrajectory = trajectory_type(DeliveryTrajectory)").body[0]]
            return node

        def visit_Assign(self, node):
            self.generic_visit(node)
            if ast.dump(node, include_attributes=False) == ast.dump(
                    ast.parse("model.encoder = encoder").body[0], include_attributes=False):
                counts["audit"] += 1
                return [node, ast.parse("verify_allowance(model, root, progress)").body[0]]
            return node

    tree = Tokens().visit(ast.parse(budget.runner_source(source)))
    if counts != {"tokens": 1, "trajectory": 1, "audit": 1}:
        raise ValueError("frozen token-repair structure changed: " + str(counts))
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def build_runner(campaign):
    source = runner_source(inspect.getsource(campaign.run))
    namespace = {**campaign.__dict__, "fresh_budget": budget.fresh_budget,
                 "trajectory_type": trajectory_type, "verify_allowance": verify_allowance}
    exec(compile(source, str(Path(__file__).resolve()) + ":recorded-runner", "exec"), namespace)
    return namespace["run"], source


def audit_cases(root):
    import torch
    from numerical_experiment.picar.fix2_data import history_batch
    from numerical_experiment.picar.storage import FrameStore
    from numerical_experiment.picar_head_awac.data import unpack_history
    from numerical_experiment.picar_head_rank.reuse import verify_file

    unit = Path(root) / "units" / SOURCE_UNIT
    directory = unit / "transactions" / SOURCE_COMMIT
    verify_file(directory / "manifest.json", SOURCE_MANIFEST)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["recovery_state"]["bytes"] > 32*1024**2:
        raise ValueError("overflow checkpoint exceeds read bound")
    verify_file(directory / "state.pt", manifest["recovery_state"])
    # This is a checksummed, locally produced simulator snapshot, including NumPy RGB rows.
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=False)
    h, episode = state["history"], state["current"]
    if not recovery_boundary(state["session"]) or len(episode["rows"]) != state["session"]["index"]:
        raise ValueError("overflow source is not the declared recovery boundary")
    sim = episode["simulator_config"]
    current = history_batch(h["live"], contexts=h["contexts"], statuses=h["statuses"],
        deadline=h["deadline"], length=4, width=sim["width"], height=sim["height"])
    frames = FrameStore(unit / "frames", readonly=True)
    cases = [("saved_overflow", current)]
    for i, row in enumerate(episode["rows"]):
        if row.get("history") and i in (0, len(episode["rows"])//2, len(episode["rows"])-1):
            cases.append((f"saved_action_{i}", unpack_history(row["history"], frames)))
    return cases


def verify_allowance(model, root, check):
    import torch
    from numerical_experiment.picar.storage import RunStore, JOURNAL_CHECKPOINT_POLICY
    from numerical_experiment.picar_head_rank.reuse import receipt, verify_file
    from numerical_experiment.picar_alignment_coverage.model import canonical_inputs

    path = Path(root) / AUDIT_DIRECTORY
    identity = {"schema_version": 1, "version": VERSION, "operation": "token_allowance",
                "settings": {"old_tokens": 2048, "new_tokens": MAX_TOKENS,
                    "source_unit": SOURCE_UNIT, "source_commit": SOURCE_COMMIT,
                    "source_manifest": SOURCE_MANIFEST},
                "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (path / "COMPLETED").exists():
        receipt(path)
        if json.loads((path / "config.json").read_text()) != {
                **identity, "checkpoint_policy": JOURNAL_CHECKPOINT_POLICY}:
            raise ValueError("token audit producer/identity changed")
        result = json.loads((path / "summary.json").read_text())
        if not result["passed"]:
            raise ValueError("token allowance previously failed acceptance")
        return result
    encoder, rows, durations = model.encoder, [], []
    base = encoder.base
    if base.max_tokens != MAX_TOKENS:
        raise ValueError("token audit requires the authorized allowance")
    original = Path(root) / "units" / SOURCE_UNIT / "transactions" / SOURCE_COMMIT
    verify_file(original / "manifest.json", SOURCE_MANIFEST)
    original_manifest = (original / "manifest.json").read_bytes()
    original_seal = json.loads(original_manifest)["recovery_state"]
    verify_file(original / "state.pt", original_seal)
    # The active child's rolling journal can prune this old snapshot later.
    # Preserve its exact bytes inside the independently sealed audit recovery.
    preserved = {"unit": SOURCE_UNIT, "commit": SOURCE_COMMIT,
                 "manifest": original_manifest, "state": (original / "state.pt").read_bytes()}
    with RunStore(path, identity, resume=path.exists(), checkpoint_policy="journal-v1") as store:
        for name, history in audit_cases(root):
            inputs = canonical_inputs(base, history)
            tokens = inputs["input_ids"].shape[1]
            accepted_before = tokens <= 2048
            if accepted_before:
                base.max_tokens = 2048
                try:
                    old = canonical_inputs(base, history)
                finally:
                    base.max_tokens = MAX_TOKENS
                if inputs.keys() != old.keys() or any(not torch.equal(inputs[k], old[k]) for k in inputs):
                    raise ValueError("allowance changed previously accepted model inputs")
            elapsed = []
            for repeat in range(4):
                encoder.clear_caches()
                torch.cuda.synchronize()
                started = time.monotonic()
                with torch.no_grad():
                    features = encoder(history)
                    model._run({**history, "visual_grid": tuple(encoder.latest_grid[k]
                               for k in ("height", "width"))}, features)
                torch.cuda.synchronize()
                seconds = time.monotonic()-started
                if repeat:
                    elapsed.append(seconds)
                    durations.append(seconds)
                check()
            rows.append({"case": name, "input_tokens": tokens,
                "accepted_by_old_allowance": accepted_before, "unchanged_inputs": True,
                "cold_seconds": elapsed})
            store.checkpoint({"rows": rows, "preserved_failure_checkpoint": preserved})
        times = torch.tensor(durations, dtype=torch.float64)
        p95, p99 = (float(torch.quantile(times, q)) for q in (.95, .99))
        passed = bool(any(r["input_tokens"] > 2048 for r in rows)
                      and all(r["input_tokens"] <= MAX_TOKENS for r in rows) and p95 <= .95 and p99 < 1.)
        result = {**identity, "passed": passed, "cases": rows, "repetitions": len(durations),
            "max_input_tokens": max(r["input_tokens"] for r in rows),
            "service_p95_seconds": p95, "service_p99_seconds": p99,
            "qualification": "Saved-history cold inference and student timing; ongoing live watchdogs unchanged",
            "input_truncation": False, "previously_accepted_inputs_unchanged": True,
            "preserved_failure_checkpoint": {"commit": SOURCE_COMMIT, "state": original_seal}}
        store.complete(result)
    encoder.clear_caches()
    print(json.dumps({"token_allowance_audit": result}, sort_keys=True), flush=True)
    if not passed:
        raise ValueError("4096-token allowance failed saved-history latency acceptance")
    return result


def resume(root, *, offline=False, clear_stop=False, support_seconds=0.):
    began = time.monotonic()
    from numerical_experiment.picar_current_context import campaign
    from numerical_experiment.picar_current_context.config import fingerprints
    from numerical_experiment.picar_head_rank.reuse import receipt
    from numerical_experiment.picar_timely_finish import _publish

    root = Path(root).resolve()
    if not math.isfinite(support_seconds) or support_seconds < 0:
        raise ValueError("support seconds must be finite and nonnegative")
    if (root / "orchestration/COMPLETED").exists():
        receipt(root / "orchestration")
        result = json.loads((root / "orchestration/summary.json").read_text())
        if result.get("assessment_replicas") != 2:
            raise ValueError("completed campaign does not contain both required paired replicas")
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
        raise ValueError("requires the unchanged two-replica 30-hour authorization")
    if ((root / "STOP").exists() or progress.get("status") == "paused") and not clear_stop:
        raise ValueError("explicit --clear-stop is required after a user pause")
    charged = progress.get("charged_seconds")
    if not isinstance(charged, (int, float)) or not math.isfinite(charged) or not 0 <= charged < 29*3600:
        raise ValueError("invalid or exhausted cumulative active-time ledger")
    runner, source = build_runner(campaign)
    payload = Path(__file__).read_bytes()
    note = {"schema_version": 1, "version": VERSION, "approved_on": "2026-12-08",
        "scientific_version": campaign.VERSION, "previous_max_tokens": 2048,
        "max_tokens": MAX_TOKENS, "input_truncation": False,
        "previously_accepted_inputs_unchanged": True, "absolute_ceiling_hours": 30.,
        "required_assessment_replicas": 2, "source_commit": SOURCE_COMMIT,
        "wrapper_sha256": hashlib.sha256(payload).hexdigest(),
        "runner_sha256": hashlib.sha256(source.encode()).hexdigest()}
    directory = root / PROTOCOL_DIRECTORY
    _publish(directory / "producer.py", payload)
    _publish(directory / "runner.py", source.encode())
    _publish(directory / "protocol.json", (json.dumps(note, sort_keys=True, indent=2)+"\n").encode())
    if clear_stop:
        (root / "STOP").unlink(missing_ok=True)
    return runner(root, resume=True, offline=offline,
                  support_seconds=max(support_seconds, progress.get("support_seconds", 0.))
                  + time.monotonic()-began)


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
