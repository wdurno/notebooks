"""Fix12 diagnostic geometric execution, never hidden student controls.

Only a coach's text may enter the learned policy. This module's direct-control
runner is a bounded CPU geometry audit, with zero learning/reward labels.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import time

from numerical_experiment.picar_coaching import video as media
from numerical_experiment.picar_spatial_student.geometry import simulator
from numerical_experiment.picar_timely_coaching.coach import (
    TimelyCoachConfig, TimelyGeometricCoach,
)
from src.robotics.protocol import Control, RobotCommand
from src.robotics.simulator import PyBulletBackend


VERSION = "plan19-fix12-geometric-audit-v1"
LEGACY_VERSION = "plan19-fix8-timely-v1"
MAX_EPISODES = 24
DEADLINE_S = 20.
# Chosen before physics outcomes. Includes offset targets and both passages;
# all before/alongside/after states are traced, not separate reset samples.
CASES = tuple((environment, seed) for environment in ("initial_A", "mid_A", "final_A")
              for seed in range(8))


class Coach(TimelyGeometricCoach):
    """Versioned existing coach. No geometric correction is assumed necessary.

    A new checkpoint cannot silently load old histories (or vice versa).
    The inherited route/motion history is complete and detached on restart.
    """

    def state_dict(self):
        return {**super().state_dict(), "coach_version": VERSION}

    def load_state_dict(self, value):
        if value.get("coach_version") != VERSION:
            raise ValueError("incompatible Fix12 geometric coach checkpoint")
        super().load_state_dict({**value, "coach_version": LEGACY_VERSION})

    def propose(self, diagnostics, config):
        proposal = super().propose(diagnostics, config)
        proposal["diagnostics"].update(coach_version=VERSION, upstream_coach_version=LEGACY_VERSION)
        return proposal


def create_coach(config=TimelyCoachConfig(), **kwargs):
    """Stable factory for ActionGuidance(coach=create_coach())."""
    return Coach(config, **kwargs)


def _phase(coach, diagnostics, cfg):
    pose = coach._pose(diagnostics)
    ox, oy = diagnostics["layout"]["obstacle"]
    sx, sy = diagnostics["layout"]["start"]
    tx, ty = diagnostics["layout"]["target"]
    angle = math.atan2(ty-sy, tx-sx)
    ex, ey = math.cos(angle), math.sin(angle)
    width = coach.geometry.half_width(cfg.calibration.steering_limit_rad,
                                     diagnostics["steering_gain"])
    support = (coach.geometry.chassis_half_length_m * abs(math.cos(pose[2]-angle))
               + width * abs(math.sin(pose[2]-angle)))
    hx, hy = coach.geometry.barrier_half_extents_m
    obstacle = hx*abs(ex)+hy*abs(ey)
    along = (pose[0]-ox)*ex+(pose[1]-oy)*ey
    margin = coach.config.clearance_margin_m + coach.config.dynamics_margin_m
    phase = ("after" if along-support > obstacle+margin else
             "before" if along+support < -obstacle-margin else "alongside")
    lateral = -(pose[0]-ox)*ey+(pose[1]-oy)*ex
    return phase, "left" if lateral >= 0 else "right"


def diagnostic_episode(environment, layout_seed, *, coach=None, check=lambda: None):
    """Propose at t, execute at t+1, hold for one second, at most 20 seconds.

    No model inference, scorer, replay, optimizer or training exposure is used.
    Stops/abstentions are retained; there is no force-forward escape policy.
    """
    if environment not in ("initial_A", "mid_A", "final_A"):
        raise ValueError("expected Initial/Medium/Final A")
    cfg = replace(simulator(fixed=environment), realtime=False, deadline_s=DEADLINE_S)
    coach = create_coach() if coach is None else coach
    coach.reset()
    started = time.perf_counter()
    with PyBulletBackend(cfg, run_id=f"fix12-geometry-{environment}-{layout_seed}") as sim:
        observation = sim.reset(seed=layout_seed)
        initial = deepcopy(sim.diagnostics())
        pending, pending_id = cfg.calibration.neutral(), None
        trace, distance, contact, wall_contact = [], 0., False, False
        previous = initial["position_m"][:2]
        minimum_wall, minimum_barrier = math.inf, math.inf
        for index in range(math.ceil(cfg.deadline_s/cfg.control_interval_s)):
            check()
            command = RobotCommand(sim.run_id, observation.session_id, index,
                observation.observation_id, pending, sim.time_s,
                cfg.control_interval_s, sim.time_s+cfg.control_interval_s)
            receipt = sim.command(command)
            if not receipt.accepted:
                raise RuntimeError(f"diagnostic command rejected: {receipt.safety_status}")
            diagnostic = sim.diagnostics()
            diagnostic.update(executed_controls=asdict(receipt.executed_controls),
                execution_deadline_s=receipt.execution_deadline_s,
                control_latency_s=cfg.control_interval_s)
            proposal = coach.propose(diagnostic, cfg)
            proposed = proposal["diagnostics"].get("planned_controls")
            pending = cfg.calibration.neutral() if proposed is None else Control(**proposed)
            cfg.calibration.validate(pending)
            phase, side = _phase(coach, diagnostic, cfg)
            # Sample contacts and inflated footprint every physics tick, not
            # just at action boundaries where a transient could be missed.
            for _ in range(round(cfg.control_interval_s/cfg.physics_dt_s)):
                sim.advance(1, training=False, capture=False)
                after = sim.diagnostics()
                pose = coach._pose(after)
                clearance = coach._clearance(pose, after, cfg)
                minimum_wall = min(minimum_wall, clearance["wall_m"])
                minimum_barrier = min(minimum_barrier, clearance["barrier_m"])
                distance += math.dist(previous, pose[:2])
                previous = pose[:2]
                contact = contact or after["target_contact"]
                # Backend contacts expose the actual walls, not an inflated
                # margin violation (which is recorded separately above).
                wall_contact = wall_contact or any(sim._p.getContactPoints(
                    sim.vehicle_id, wall, physicsClientId=sim.client_id) for wall in sim.wall_ids)
                if after["end_reason"]:
                    break
            result = sim.advance(0, training=False)
            observation = result.observation
            trace.append({"decision_id": index, "proposed_at_s": diagnostic["simulator_time_s"],
                "time_s": sim.time_s, "phase": phase, "side": side,
                "position_m": list(after["position_m"]), "proposal": proposal,
                "executed_proposal_id": pending_id, "receipt": asdict(receipt),
                "runtime_status": "diagnostic geometric execution; no policy inference",
                "route_progress_m": coach.state_dict()["state"]["route_progress_m"],
                "target_distance_m": math.dist(after["position_m"][:2], after["layout"]["target"])})
            pending_id = index
            if result.terminated or result.truncated:
                break
        final = sim.diagnostics()
        assert sim.exposure_intervals == 0., "diagnostic acquired training exposure"
        phases = sorted({row["phase"] for row in trace})
        alongside = [row["side"] for row in trace if row["phase"] == "alongside"]
        maneuvers = [row["proposal"]["maneuver"] for row in trace]
        reasons = [row["proposal"]["reason"] for row in trace]
        stops = sum(name == "stop" for name in maneuvers)
        replan = reasons.count("brake_before_replanning")
        initial_distance = math.dist(initial["position_m"][:2], initial["layout"]["target"])
        return {"environment": environment, "label": {"initial_A": "Initial A", "mid_A": "Medium A",
                    "final_A": "Final A"}[environment], "layout_seed": layout_seed,
            "layout": initial["layout"], "simulator_config": asdict(cfg),
            "coach_version": VERSION, "controller": "TimelyGeometricCoach", "trace": trace,
            "stop_count": stops, "replan_count": replan,
            "abstention_count": sum(name is None for name in maneuvers),
            "reason_counts": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
            "repeated_stop_replan": replan >= 2, "phases_seen": phases,
            "passage_side": alongside[0] if alongside else None,
            "passed_barrier": _phase(coach, final, cfg)[0] == "after",
            "progress_m": initial_distance-math.dist(final["position_m"][:2], final["layout"]["target"]),
            "distance_m": distance, "target_contact": contact, "wall_contact": wall_contact,
            "minimum_inflated_wall_clearance_m": minimum_wall,
            "minimum_inflated_barrier_clearance_m": minimum_barrier,
            "success": final["end_reason"] == "success", "collision": final["unsafe_contact"],
            "timeout": final["end_reason"] == "deadline", "end_reason": final["end_reason"],
            "elapsed_s": sim.episode_time_s, "wall_elapsed_s": time.perf_counter()-started,
            "deadline_s": cfg.deadline_s, "latency_s": cfg.control_interval_s,
            "learning_samples": 0, "diagnostic_only": True}


def audit(store, check):
    """Resumable preselected 24-episode audit in a new campaign-owned unit.

    Completed episodes have immutable JSON artifacts. Interrupted episodes are
    explicitly checkpointed and retried as the same diagnostic case; they do
    not masquerade as new training/evaluation samples.
    """
    media._writable(store)
    identity = {"schema_version": 1, "coach_version": VERSION,
        "cases": [list(case) for case in CASES], "deadline_s": DEADLINE_S,
        "coach_config": asdict(TimelyCoachConfig()),
        "producer_sha256": media._digest(__file__)}
    state = store.load_checkpoint(trusted=True)
    if state is None:
        state = {"identity": identity, "rows": [], "artifacts": [], "incomplete_attempts": []}
    if (state.get("identity") != identity or len(state["rows"]) != len(state["artifacts"])
            or len(state["rows"]) > MAX_EPISODES):
        raise ValueError("incompatible Fix12 coaching audit checkpoint")
    for index, (row, artifact) in enumerate(zip(state["rows"], state["artifacts"])):
        if (row["environment"], row["layout_seed"]) != CASES[index]:
            raise ValueError("incompatible Fix12 coaching audit case order")
        path = media._safe(store.root, Path(store.root)/artifact["path"])
        if not path.is_file() or media._digest(path) != artifact["sha256"]:
            raise ValueError("missing/changed coaching audit artifact")
    check()
    for environment, seed in CASES[len(state["rows"]):]:
        path = Path(store.root)/"coach_audit"/f"{environment}-{seed:04d}.json"
        try:
            if path.exists():
                # A durable episode can precede its campaign checkpoint.
                result = json.loads(path.read_bytes())
                if (result["environment"], result["layout_seed"], result["coach_version"]) != (environment, seed, VERSION):
                    raise ValueError("conflicting uncommitted coaching audit artifact")
            else:
                result = diagnostic_episode(environment, seed, check=check)
                media._publish_bytes(store, path, media._bytes(result))
        except BaseException as exc:
            state["incomplete_attempts"].append({"environment": environment, "layout_seed": seed,
                "status": "interrupted", "reason": type(exc).__name__+": "+str(exc)})
            store.checkpoint(state, progress={"stage": "coaching audit interrupted", "n": len(state["rows"]),
                                             "total": len(CASES)})
            raise
        state["rows"].append({k: v for k, v in result.items() if k != "trace"})
        state["artifacts"].append({"path": str(path.relative_to(store.root)), "sha256": media._digest(path)})
        store.checkpoint(state, progress={"stage": "Fix12 geometric coach audit",
            "n": len(state["rows"]), "total": len(CASES)})
        check()
    return {**state, "diagnostic_only": True, "learning_samples": 0,
        "episodes": len(state["rows"]), "episode_limit": MAX_EPISODES,
        "coach_correction": None,
        "qualification": "Preselected development geometry diagnostics, not student controls or training labels. "
            "Repeated stops and incomplete passages remain failures; no navigation guarantee."}
