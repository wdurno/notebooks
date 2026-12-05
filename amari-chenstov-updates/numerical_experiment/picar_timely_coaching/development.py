"""Small, diagnostic-only closed-loop checks with the actual one-action delay."""

from dataclasses import asdict, replace
import math
import random

import numpy as np

from src.robotics.protocol import Control, RobotCommand
from src.robotics.simulator import PyBulletBackend
from numerical_experiment.picar_head_awac.config import simulator
from numerical_experiment.picar_coaching.coach import GeometricCoach, CoachingWindows
from .config import seed


def controls_for(proposal, calibration):
    maneuver = proposal.get("maneuver") or "stop"
    if maneuver == "stop":
        return calibration.neutral()
    if maneuver == "reverse":
        return Control(tilt_rad=calibration.tilt_neutral_rad, drive_mps=-calibration.reverse_limit_mps)
    turn = -1 if maneuver.endswith("left") else 1 if maneuver.endswith("right") else 0
    return Control(tilt_rad=calibration.tilt_neutral_rad,
        steering_rad=turn * calibration.steering_limit_rad, drive_mps=calibration.forward_limit_mps)


def diagnostic_episode(environment, layout, *, coach=None, probability=1., legacy=False):
    """Propose at t, execute at t+1, hold until t+2; no learner/reward labels."""
    from .coach import TimelyGeometricCoach
    cfg = replace(simulator(fixed=environment), realtime=False)
    coach = coach or TimelyGeometricCoach()
    rng = random.Random(seed(f"geometry-gates:{environment}:{layout}"))
    windows = CoachingWindows(seed(f"geometry-gates:{environment}:{layout}"), initialization=True) if legacy else None
    with PyBulletBackend(cfg, run_id=f"fix8-geometry-{environment}-{layout}") as sim:
        observation = sim.reset(seed=layout)
        pending, executed = cfg.calibration.neutral(), cfg.calibration.neutral()
        trace = []
        for index in range(24):
            command = RobotCommand(sim.run_id, observation.session_id, index, observation.observation_id,
                pending, sim.time_s, cfg.control_interval_s, sim.time_s + cfg.control_interval_s)
            receipt = sim.command(command)
            if not receipt.accepted:
                break
            executed = pending
            diagnostic = sim.diagnostics()
            diagnostic["executed_controls"] = asdict(executed)
            diagnostic["control_latency_s"] = cfg.control_interval_s
            proposal = coach.propose(diagnostic, cfg)
            if legacy:
                cue = windows.advance(sim.time_s, index, diagnostic, cfg)
                available = bool(cue.get("text"))
                proposal = windows.coach.propose(diagnostic, cfg) if available else {"maneuver": "forward"}
                # The old delivered instruction is deliberately retained for
                # its whole window, rather than silently using the new proposal.
                if available:
                    active = next(c for w in windows.windows for c in w["instructions"]
                                  if c["instruction_id"] == cue["instruction_id"])
                    proposal = {"text": active["text"], "maneuver": active["maneuver"]}
            else:
                available = rng.random() < probability
            pending = controls_for(proposal if available else {"maneuver": "forward"}, cfg.calibration)
            after = sim.advance(round(cfg.control_interval_s / cfg.physics_dt_s), training=False)
            trace.append({"time_s": sim.time_s, "cue": proposal.get("text") if available else None,
                "available": available, "requested_maneuver": proposal.get("maneuver"),
                "executed": asdict(executed), "position_m": sim.diagnostics()["position_m"],
                "reason": proposal.get("reason")})
            observation = after.observation
            if after.terminated or after.truncated:
                break
        d = sim.diagnostics()
        return {"environment": environment, "layout_seed": layout,
            "success": d.get("end_reason") == "success", "end_reason": d.get("end_reason"),
            "collision": bool(d.get("unsafe_contact")), "diagnostic_only": True,
            "latency_s": cfg.control_interval_s, "probability": probability,
            "controller": "legacy four-second" if legacy else "timely per-action",
            "trace": trace, "learning_samples": 0}


def geometry_audit(store, check):
    state = store.load_checkpoint(trusted=True) or {"rows": [], "cursor": 0}
    cases = [(environment, layout, mode) for environment in ("initial_A", "moderate_A")
             for layout in (0, 1, 2) for mode in ("legacy", "always", "half")]
    for environment, layout, mode in cases[state["cursor"]:]:
        result = diagnostic_episode(environment, layout, probability=.5 if mode != "always" else 1., legacy=mode == "legacy")
        state["rows"].append(result)
        state["cursor"] += 1
        store.checkpoint(state, progress={"stage": "closed-loop geometry with one-action delay",
            "n": state["cursor"], "total": len(cases), "latest": {k: v for k, v in result.items() if k != "trace"}})
        check()
    return {"rows": state["rows"], "learning_samples": 0, "diagnostic_only": True,
        "qualification": "Preselected development cases. Half-guided geometric execution uses straight driving on unguided decisions; Qwen/student choose their own unguided actions."}
