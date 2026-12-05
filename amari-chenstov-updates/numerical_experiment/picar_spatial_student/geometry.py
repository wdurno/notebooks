"""Fix 9 privileged geometry diagnostics, never demonstrations or rewards."""

from dataclasses import asdict, replace
import hashlib
import io
import json
import math
from pathlib import Path
import time

from numerical_experiment.picar_head_awac.config import simulator as inherited_simulator
from src.robotics.spatial_curriculum import (
    LAYOUT_VERSION, difficulty, geometry_audit as layout_audit, sample_layout,
)

FIXED_EXPOSURES = {"initial_A": 0., "mid_A": .5, "final_A": 1.}
LABELS = {"initial_A": "Initial A", "mid_A": "Mid A", "final_A": "Final A"}
# Chosen before physics outcomes. Never filter later collection/evaluation seeds.
PHYSICS_CASES = (("initial_A", 4), ("initial_A", 5), ("mid_A", 2), ("mid_A", 7),
                 ("final_A", 0), ("final_A", 1), ("final_A", 4), ("final_A", 5))
AUDIT_FRACTIONS = (0., .125, .25, .375, .5, .625, .75, .875, 1.)
EXAMPLE_CASES = (("initial_A", 4), ("mid_A", 4), ("final_A", 4))
AUDIT_SCHEMA = 1


def simulator(exposure=0, total=1024, fixed=None, width=320, height=240):
    """A-only config, with geometry pinned to the current reset acquisition.

    Physical/action clocks, calibration and textures are inherited unchanged.
    Reset passes its actual exposure separately, preserving endpoint overshoot
    in diagnostics. Construct a fresh config at each episode, not each action.
    """
    difficulty(exposure, total)
    if fixed is not None and fixed not in FIXED_EXPOSURES:
        raise ValueError("fixed must be initial_A, mid_A, final_A or None")
    actual = float(exposure) if fixed is None else FIXED_EXPOSURES[fixed] * total
    return replace(inherited_simulator(), layout_version=LAYOUT_VERSION,
                   curriculum_exposure_override=actual, curriculum_total_intervals=total,
                   total_training_intervals=total, domain_override="A", staged_curriculum=False,
                   width=width, height=height)


def audit(*, seeds=range(1024), exposures=None):
    """Pure deterministic audit; default 9,216 accepted draws, no I/O/physics."""
    return layout_audit(replace(simulator(), curriculum_exposure_override=None),
                        seeds=seeds, exposures=exposures)


def diagnostic_episode(environment, layout_seed):
    """Execute timely categorical controls with the actual one-action delay.

    This is a CPU-only feasibility diagnostic. No training samples, action
    labels, reward estimates, Qwen inference, or demonstration artifacts result.
    """
    from numerical_experiment.picar_timely_coaching.coach import TimelyGeometricCoach
    from numerical_experiment.picar_timely_coaching.development import controls_for
    from src.robotics.protocol import RobotCommand
    from src.robotics.simulator import PyBulletBackend

    started = time.perf_counter()
    cfg = replace(simulator(fixed=environment), realtime=False)
    coach = TimelyGeometricCoach()
    with PyBulletBackend(cfg, run_id=f"fix9-geometry-{environment}-{layout_seed}") as sim:
        observation = sim.reset(seed=layout_seed)
        initial = sim.diagnostics()["layout"]
        pending, trace = cfg.calibration.neutral(), []
        for index in range(math.ceil(cfg.deadline_s / cfg.control_interval_s)):
            command = RobotCommand(sim.run_id, observation.session_id, index, observation.observation_id,
                pending, sim.time_s, cfg.control_interval_s, sim.time_s + cfg.control_interval_s)
            receipt = sim.command(command)
            if not receipt.accepted:
                raise RuntimeError(f"diagnostic command rejected: {receipt}")
            diagnostic = sim.diagnostics()
            diagnostic.update(executed_controls=asdict(pending), control_latency_s=cfg.control_interval_s)
            proposal = coach.propose(diagnostic, cfg)
            pending = controls_for(proposal, cfg.calibration)
            after = sim.advance(round(cfg.control_interval_s / cfg.physics_dt_s), training=False)
            trace.append({"time_s": sim.time_s, "text": proposal["text"],
                "maneuver": proposal["maneuver"], "reason": proposal["reason"],
                "executed_controls": asdict(receipt.executed_controls),
                "position_m": list(sim.diagnostics()["position_m"]),
                "planning_elapsed_s": proposal["diagnostics"]["planning_elapsed_s"]})
            observation = after.observation
            if after.terminated or after.truncated:
                break
        final = sim.diagnostics()
        assert sim.exposure_intervals == 0., "diagnostic must not acquire training samples"
        return {"environment": environment, "label": LABELS[environment], "layout_seed": layout_seed,
            "layout": initial, "difficulty": initial["curriculum"]["difficulty"],
            "success": final["end_reason"] == "success", "end_reason": final["end_reason"],
            "collision": final["unsafe_contact"], "elapsed_s": sim.episode_time_s,
            "wall_elapsed_s": time.perf_counter() - started, "trace": trace,
            "latency_s": cfg.control_interval_s, "deadline_s": cfg.deadline_s,
            "learning_samples": 0, "diagnostic_only": True, "controller": "TimelyGeometricCoach"}


def _save_example(store, environment, layout_seed):
    from PIL import Image
    from numerical_experiment.picar.storage import _atomic_bytes
    from src.robotics.simulator import PyBulletBackend

    root = Path(store.root)
    if any((parent / "COMPLETED").exists() for parent in (root, *root.parents)):
        raise RuntimeError("geometry examples cannot mutate a completed run")
    name = f"geometry-{environment}-seed-{layout_seed}.png"
    cfg = replace(simulator(fixed=environment, width=640, height=480), realtime=False)
    with PyBulletBackend(cfg, run_id=f"fix9-example-{environment}") as sim:
        sim.reset(seed=layout_seed)
        buffer = io.BytesIO()
        Image.fromarray(sim.render_topdown()).save(buffer, format="PNG")
        layout = sim.diagnostics()["layout"]
    payload = buffer.getvalue()
    path = root / name
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("uncommitted geometry example differs from deterministic render")
    else:
        _atomic_bytes(path, payload)
    return {"environment": environment, "label": LABELS[environment], "layout_seed": layout_seed,
            "path": name, "sha256": hashlib.sha256(payload).hexdigest(),
            "layout": json.loads(json.dumps(layout)), "diagnostic_only": True, "privileged": True}


def geometry_audit(store, check):
    """Resumable layout sweep + fixed small physics panel; RunStore owns I/O.

    Checkpoint each cheap exposure and completed rollout. An interruption within
    a rollout repeats only that deterministic case. Incompatible saved panels
    fail instead of mixing geometry versions or silently repairing artifacts.
    """
    identity = {"schema_version": AUDIT_SCHEMA, "layout_version": LAYOUT_VERSION,
                "config": asdict(simulator()), "seeds": list(range(1024)),
                "exposure_fractions": list(AUDIT_FRACTIONS),
                "physics_cases": [list(v) for v in PHYSICS_CASES],
                "example_cases": [list(v) for v in EXAMPLE_CASES]}
    identity = json.loads(json.dumps(identity))
    state = store.load_checkpoint(trusted=True)
    if state is None:
        state = {"identity": identity, "layout_rows": [], "rows": [], "layout_summary": None,
                 "target_law_digest": None, "examples": []}
    if state.get("identity") != identity:
        raise ValueError("incompatible spatial geometry audit checkpoint")
    if (len(state["layout_rows"]) > len(AUDIT_FRACTIONS) or len(state["rows"]) > len(PHYSICS_CASES)
            or len(state["examples"]) > len(EXAMPLE_CASES)
            or (state["rows"] and len(state["layout_rows"]) != len(AUDIT_FRACTIONS))
            or (state["examples"] and len(state["rows"]) != len(PHYSICS_CASES))):
        raise ValueError("invalid spatial geometry audit cursors")
    for example in state["examples"]:
        path = Path(store.root) / example["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != example["sha256"]:
            raise ValueError("missing or incompatible committed geometry example")

    def checkpoint(stage, count, total):
        store.checkpoint(state, progress={"stage": stage, "n": count, "total": total})
        check()

    check()
    for fraction in AUDIT_FRACTIONS[len(state["layout_rows"]):]:
        result = audit(exposures=[fraction * 1024])
        if state["target_law_digest"] not in (None, result["target_law_digest"]):
            raise ValueError("target law changed across difficulty")
        state["target_law_digest"] = result["target_law_digest"]
        state["layout_rows"].append(result["rows"][0])
        state["layout_summary"] = {k: v for k, v in result.items() if k != "rows"}
        checkpoint("spatial cheap layouts", len(state["layout_rows"]), len(AUDIT_FRACTIONS))
    for environment, layout_seed in PHYSICS_CASES[len(state["rows"]):]:
        state["rows"].append(diagnostic_episode(environment, layout_seed))
        checkpoint("spatial timely physics diagnostic", len(state["rows"]), len(PHYSICS_CASES))
    for environment, layout_seed in EXAMPLE_CASES[len(state["examples"]):]:
        state["examples"].append(_save_example(store, environment, layout_seed))
        checkpoint("spatial top-down examples", len(state["examples"]), len(EXAMPLE_CASES))
    # The resumable sweep uses separate pure calls. Compare accepted bearing
    # summaries explicitly across difficulties, in addition to pure-audit tests.
    fields = ("bearing_quantiles_deg", "bearing_within_5deg_fraction", "bearing_left_fraction", "bearing_right_fraction")
    constant = all(all(row[k] == state["layout_rows"][0][k] for k in fields)
                   for row in state["layout_rows"])
    return {"layout": {**state["layout_summary"], "rows": state["layout_rows"],
                       "target_law_paired_constant": constant},
            "rows": state["rows"], "physics_cases": identity["physics_cases"], "examples": state["examples"],
            "physics_successes": sum(v["success"] for v in state["rows"]),
            "physics_collisions": sum(v["collision"] for v in state["rows"]),
            "diagnostic_only": True, "learning_samples": 0,
            "qualification": "Preselected CPU development cases, not a population success guarantee; geometric controls never enter training."}
