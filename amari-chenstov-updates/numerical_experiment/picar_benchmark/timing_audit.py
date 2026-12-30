"""Simulator-only hold-last diagnostic on the scored qualification layouts."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import time

import torch

from src.robotics.protocol import RobotCommand

from . import campaign, foundation as visual, long_fit, repair, repair_sim, storage, teacher


ROOT = long_fit.EXTEND_ROOT.with_name("foundation-timing-audit-v1")
DELAY_S = .1


def terminal(measured):
    return (measured.timed_out or measured.target_contact or measured.unsafe_contact
            or teacher.common_outcome(measured).complete)


def hold_last(scene, choice, policy, delay_s=DELAY_S):
    """Extend the command within the simulator only; never change a PiCar lease."""
    with teacher.environment(scene.task, scene) as sim:
        obs = sim.reset(seed=scene.seed)
        dt = sim.config.physics_dt_s
        period = sim.config.control_interval_s
        lag = round(delay_s / dt)
        slot = round(period / dt)
        if not 0 < lag < slot:
            raise ValueError("A hold-last comparison needs a positive delay shorter than one decision interval")
        tick = 0
        while not terminal(sim.measurements()):
            control = policy(obs, choice)
            teacher.action_weights(control, sim.config.calibration)
            sim.advance(lag, training=False, capture=False)
            if terminal(sim.measurements()):
                break
            tick += 1
            # Both modes wait on the same clock. The previous command remains
            # valid until the next delivery, not just until the next capture.
            receipt = sim.command(RobotCommand(sim.run_id, sim.session_id, tick,
                                                obs.observation_id, control, sim.time_s,
                                                period, sim.time_s + period))
            if not receipt.accepted:
                raise RuntimeError(f"Timing diagnostic command rejected: {receipt.safety_status}")
            obs = sim.advance(slot - lag, training=False).observation
        measured = sim.measurements()
        return {**asdict(measured), **asdict(teacher.private_score(measured, choice)), "choice": choice,
                "intervals": tick, "fallback_physics_ticks": sim.diagnostics()["fallback_ticks"]}


def archived_rows(source, key, scene):
    unit = storage.sealed(source, key, verify=True)
    if unit is None or unit["layout"] != scene.seed:
        raise RuntimeError(f"Timing diagnostic requires the archived paired layout: {key}")
    by_choice = {row["choice"]: row for row in unit["rows"]}
    if set(by_choice) != set(teacher.CONVENTIONS[scene.task]):
        raise RuntimeError(f"Choice coverage differs: {key}")
    return by_choice


def summarize(rows):
    result = {}
    for choice in visual.CHOICES:
        subset = [r for r in rows if r["choice"] == choice]
        result[choice] = {
            "n": len(subset),
            "successes": {mode: sum(r[mode]["success"] for r in subset)
                          for mode in ("nominal", "neutral_gap", "hold_last")},
            "hold_minus_gap_pairs": {
                "gained": sum(r["hold_last"]["success"] and not r["neutral_gap"]["success"] for r in subset),
                "lost": sum(not r["hold_last"]["success"] and r["neutral_gap"]["success"] for r in subset),
            },
            "hold_failures": dict(Counter(r["hold_last"]["reason"] for r in subset
                                          if not r["hold_last"]["success"])),
        }
    return result


def run(root, source, *, resume=False):
    started = time.monotonic()
    bank = storage.sealed(source, "layouts-qualification", verify=True)
    checkpoint = long_fit.checkpoint_key("targeted", 19200)
    if bank is None or storage.sealed(source, checkpoint, verify=True) is None:
        raise RuntimeError("Missing the sealed qualification inputs")
    sources = storage.read(source / "config.json")["contract"]["sources"]
    prior = storage.read(source / "repair-contract.json")
    data_contract = Path(prior["data_run"]) / "repair-contract.json"
    if storage.digest(data_contract) != prior["data_contract"]:
        raise RuntimeError("The underlying repair contract changed")
    if (sources != campaign.sources()
            or storage.read(data_contract)["repair_sources"]["repair_sim.py"]
            != storage.digest(Path(repair_sim.__file__))):
        raise RuntimeError("The original qualification physics or scoring source changed")
    scenes = [teacher.Layout(**row) for row in bank["accepted"]]
    if Counter(scene.task for scene in scenes) != {"stop": 50, "passage": 50}:
        raise RuntimeError("Expected the full qualification panel")
    with storage.locked(root):
        references = ["layouts-qualification", checkpoint]
        references += [f"score-qualification-{kind}-{i:03d}"
                       for kind in ("nominal", "delayed") for i in range(len(scenes))]
        contract = {"source": str(source), "delay_s": DELAY_S, "source_code": storage.digest(Path(__file__)),
                    "receipts": {key: storage.digest(source / "units" / key / "COMPLETED")
                                 for key in references}}
        path = root / "config.json"
        if path.exists():
            if not resume or storage.read(path) != contract:
                raise RuntimeError("Use --resume with the identical timing audit contract")
        else:
            storage.write(path, contract)
        completed = storage.sealed(root, "timing-summary", verify=True)
        if completed is not None:
            return completed
        device = torch.device("cuda")
        model = repair.load_model(source / "units" / checkpoint / "fit.pt", device)
        rows = []
        for i, scene in enumerate(scenes):
            key = f"layout-{i:03d}"
            result = storage.sealed(root, key, verify=True)
            if result is None:
                nominal = archived_rows(source, f"score-qualification-nominal-{i:03d}", scene)
                gap = archived_rows(source, f"score-qualification-delayed-{i:03d}", scene)
                result = {"seed": scene.seed, "rows": []}
                for choice in teacher.CONVENTIONS[scene.task]:
                    # Verify a matched case from each task before relying on the
                    # already-scored neutral-gap arm for the full comparison.
                    if i in (0, len(scenes) // 2):
                        control_check, *_ = repair_sim.rollout(
                            scene, choice, policy=visual.make_policy(model, device), delay_s=DELAY_S)
                        for field in ("success", "reason", "first_gate", "intervals"):
                            if control_check[field] != gap[choice][field]:
                                raise RuntimeError(f"Archived neutral-gap replay differs: {choice}, {field}")
                    row = hold_last(scene, choice, visual.make_policy(model, device))
                    if row["fallback_physics_ticks"] != round(DELAY_S / teacher.config(scene.task).physics_dt_s):
                        raise RuntimeError("Hold-last experienced recurrent fallbacks")
                    result["rows"].append({"choice": choice, "nominal": nominal[choice],
                                           "neutral_gap": gap[choice], "hold_last": row})
                with storage.unit(root, key) as pending:
                    storage.write(pending / "summary.json", result)
            rows.extend(result["rows"])
            if (i + 1) % 20 == 0:
                print(f"Scored {i + 1}/{len(scenes)} paired layouts", flush=True)
        summary = {"counts": summarize(rows), "scope": "diagnostic_only", "retuned": False,
                   "seconds_this_invocation": time.monotonic() - started}
        with storage.unit(root, "timing-summary") as pending:
            storage.write(pending / "summary.json", summary)
        return summary


def main(argv=None):
    import json
    import os

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--source", default=long_fit.EXTEND_ROOT, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    root, source = args.root.resolve(), args.source.resolve()
    if root == source or root.is_relative_to(source):
        parser.error("Choose a separate diagnostic run directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    print(json.dumps(run(root, source, resume=args.resume), indent=2), flush=True)


if __name__ == "__main__":
    main()
