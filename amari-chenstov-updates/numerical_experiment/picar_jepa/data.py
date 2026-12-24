"""Plan 23 camera/control episodes. Training inputs are RGB, action and dt only."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from numerical_experiment.picar.storage import FrameStore
from numerical_experiment.picar_creativity import VERSION as ARCHIVE_VERSION
from numerical_experiment.picar_creativity.config import CONDITIONS
from numerical_experiment.picar_creativity.environment import (
    CreativityBackend, layout_difficulty, simulator_config,
)
from numerical_experiment.picar_head_rank.reuse import receipt
from src.robotics.curriculum import direct_path_blocked
from src.robotics.protocol import Control
from src.robotics.simulator import SimulatorConfig, vertical_fov_deg


IMAGE_SIZE = (160, 120)  # width, height
ACTION_FIELDS = ("pan_rad", "tilt_rad", "steering_rad", "drive_mps")
GEOMETRY_FIELDS = ("bearing_rad", "distance_m", "clearance_m", "blocked", "heading_rad")
TRAIN_FIELDS = ("rgb", "action", "dt")
_MEDIA_VERSION = "plan22-creativity-media-v1"
_CLOCK_TOL = 2e-6  # The archived segment boundaries were accumulated in float64.


def _close(a, b):
    return math.isclose(a, b, abs_tol=_CLOCK_TOL, rel_tol=0.)


def _size(size):
    if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("size must be (positive width, positive height)")
    return tuple(size)


def _control_vector(control):
    value = [control[k] for k in ACTION_FIELDS] if isinstance(control, dict) else control
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("expected four finite executed control channels")
    return value


def _mean_execution(segments, start, end):
    cursor = start
    total = np.zeros(4)
    cleaned = []
    for segment in segments:
        lo, hi = float(segment["start_time"]), float(segment["end_time"])
        source = segment["source"]
        if (not _close(lo, cursor) or not lo < hi <= end + _CLOCK_TOL
                or source not in ("accepted_command", "expiry_neutral")):
            raise ValueError("execution segments overlap, leave a gap, or exceed capture bounds")
        executed = _control_vector(segment["executed"])
        cleaned.append({"start_time": lo, "end_time": hi, "executed": executed.tolist(), "source": source})
        total += (hi - lo) * executed
        cursor = hi
    if not segments or not _close(cursor, end):
        raise ValueError("execution does not cover the capture interval")
    mixed = any(s["executed"] != cleaned[0]["executed"] for s in cleaned[1:])
    return total / (end - start), cleaned, mixed


def _episode(rgb, action, dt, geometry, *, contact, visible=None, seed, difficulty, source, terminal,
             episode_id, maneuver, metadata):
    return {"rgb": np.stack(rgb), "action": np.asarray(action, dtype=np.float32),
            "dt": np.asarray(dt, dtype=np.float32), "geometry": np.asarray(geometry, dtype=np.float32),
            **({"contact": np.asarray(contact, dtype=bool)} if contact is not None else {}),
            **({"visible": np.asarray(visible, dtype=bool)} if visible is not None else {}),
            "seed": seed, "difficulty": difficulty, "source": source, "terminal": bool(terminal),
            "episode_id": episode_id, "maneuver": maneuver,
            "metadata": {"layout_family": seed, **metadata}}


def _archive_units(root):
    if (root / "COMPLETED").is_file():
        candidates = [root]
    elif (root / "units").is_dir():
        candidates = sorted((root / "units").glob("path-*/COMPLETED"))
        candidates = [path.parent for path in candidates]
    else:
        raise ValueError(f"no sealed Plan 22 practice units under {root}")
    found = set()
    for unit in candidates:
        seal = receipt(unit)
        config = json.loads((unit / "config.json").read_bytes())
        condition = config.get("settings", {}).get("condition")
        operation = f"path-{condition}"
        if (config.get("version") != ARCHIVE_VERSION or condition not in CONDITIONS
                or config.get("operation") != operation or operation in found):
            raise ValueError(f"unexpected or duplicate Plan 22 practice unit: {unit}")
        found.add(operation)
        summary = json.loads((unit / "summary.json").read_bytes())
        if summary["operation"] != operation:
            raise ValueError(f"Plan 22 practice summary identity differs: {unit}")
        manifest = json.loads((unit / "manifest.json").read_bytes())
        archive = manifest.get("archive")
        frame_root = Path(archive["root"]) if archive else unit
        yield unit, condition, seal["manifest_sha256"], summary["episodes"], FrameStore(frame_root / "frames", readonly=True)
    if not found:
        raise ValueError(f"no sealed Plan 22 practice units under {root}")


def _archive_episode(unit, condition, seal, ep, frames, size):
    media = ep["media_source"]
    relative = Path(media["path"])
    path = unit / relative
    if (relative.parent != Path("coaching_media") or not path.name.endswith(".episode.json")
            or path.is_symlink() or path.resolve().parent != unit / "coaching_media"
            or not path.is_file() or path.stat().st_size > 128 * 1024 * 1024):
        raise ValueError("invalid archived episode receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != media["sha256"]:
        raise ValueError("archived episode receipt checksum differs")
    payload = json.loads(raw)
    header, rows, snapshots = payload["episode"], payload["rows"], payload["frames"]
    n = ep["interval_count"]
    expected = {"version": _MEDIA_VERSION, "condition": condition, "phase": "assessment",
                "checkpoint": ep["n"], "episode_id": ep["episode_id"], "seed": ep["seed"]}
    if (payload["identity"] != expected or media["schema_version"] != 1 or payload["schema_version"] != 1
            or header["evaluation"] is not False or header["environment"] is not None
            or header["n"] != ep["n"] or header["difficulty"] != ep["difficulty"]
            or header["end_reason"] != ep["end_reason"] or not 0 < n <= 10_000
            or not n == len(rows) == len(snapshots) == media["camera_frames"] == media["snapshots"]):
        raise ValueError("archived episode identity or row count differs")

    refs = [r["frame_ref"] for r in rows]
    if payload["provenance"]["camera_frame_refs"] != refs:
        raise ValueError("archived frame order differs from receipt")
    refs.insert(0, header["initial_frame_ref"])
    start = float(header["initial_frame_time"])
    first = snapshots[0]
    if not _close(start, first["clock_start_ticks"] * first["config"]["physics_dt_s"]):
        raise ValueError("initial frame is not at episode reset")
    rgb, action, dt, segments, mixed, fallback, contact_seconds = [], [], [], [], [], [], []
    for i, (row, snapshot) in enumerate(zip(rows, snapshots)):
        end = float(row["end_time"])
        # The sealed media digest authenticates each snapshot; use only its capture clock and identity.
        if (row["id"] != f"{ep['episode_id']}:{i}" or row["arrival"] != ep["n"] + i
                or snapshot["seed"] != ep["seed"] or snapshot["run_id"] != first["run_id"]
                or snapshot["reset_count"] != first["reset_count"]
                or not _close(end, snapshot["observations"][-1][1])
                or not start < end or not _close(end - start, row["elapsed"])
                or (i != n - 1 and (row["terminal"] or row["truncated"]))):
            raise ValueError("archived captures are not a contiguous episode")
        mean, executed, is_mixed = _mean_execution(row["execution_segments"], start, end)
        action.append(mean)
        dt.append(end - start)
        segments.append(executed)
        mixed.append(is_mixed)
        fallback.append(bool(row.get("fallback")) or any(s["source"] == "expiry_neutral" for s in executed))
        contact_seconds.append(row.get("timing", {}).get("contact", {}).get("unsafe_contact_s"))
        start = end

    last = rows[-1]
    budget = ep.get("budget_truncated", False)
    if (last["end_reason"] != header["end_reason"] or bool(last["terminal"]) == budget
            or bool(last["truncated"]) != budget):
        raise ValueError("invalid archived terminal or budget boundary")
    native = first["config"]["width"], first["config"]["height"]
    for ref in refs:
        frame = frames.get(ref)
        if frame.shape != (native[1], native[0], 3):
            raise ValueError("archived RGB shape differs from capture configuration")
        if size is not None and size != native:
            from PIL import Image

            frame = np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BOX))
        rgb.append(frame)
    contact_known = all(value is not None for value in contact_seconds)
    if contact_known and any(not math.isfinite(s) or not 0 <= s <= t + _CLOCK_TOL
                             for s, t in zip(contact_seconds, dt)):
        raise ValueError("archived contact duration exceeds the capture interval")
    return _episode(rgb, action, dt, np.full((n + 1, 5), np.nan),
                    contact=[s > 0 for s in contact_seconds] if contact_known else None,
                    seed=ep["seed"], difficulty=ep["difficulty"], source="archive", terminal=last["terminal"],
                    episode_id=f"archive:{condition}:{ep['episode_id']}", maneuver="logged",
                    metadata={"original_episode_id": ep["episode_id"], "condition": condition, "unit_seal": seal,
                              "media_sha256": media["sha256"], "end_reason": header["end_reason"],
                              "budget_truncated": budget, "native_size": list(native),
                              "simulated_seconds": math.fsum(dt), "mixed": mixed, "fallback": fallback,
                              "segments": segments, "contact_seconds": math.fsum(contact_seconds) if contact_known else None})


def archive_episodes(root, *, size=IMAGE_SIZE, audit=None):
    """Yield sealed Plan 22 assessment *practice* clips, without replaying physics.

    Accept a campaign directory or one sealed practice unit. Use size=None for
    native pixels. Bad episode media omits the entire clip, never joins fragments;
    optional audit is populated incrementally with counts and rejection reasons.
    An invalid unit seal raises rather than trusting its episode inventory.
    """
    root = Path(root).resolve()
    size = None if size is None else _size(size)
    audit = {} if audit is None else audit
    for key in ("episodes", "rows", "usable_episodes", "usable_rows", "unusable_episodes", "unusable_rows"):
        audit.setdefault(key, 0)
    rejected = audit.setdefault("rejections", [])
    seen = set()
    for unit, condition, seal, episodes, frames in _archive_units(root):
        for ep in episodes:
            if ep.get("evaluation") is not False or not ep.get("episode_id", "").startswith("train:"):
                continue
            n = ep["interval_count"]
            audit["episodes"] += 1
            audit["rows"] += n
            key = condition, ep["episode_id"]
            try:
                if (key in seen or ep.get("complete") is not True or ep.get("phase") != "assessment"
                        or ep.get("condition") != condition):
                    raise ValueError("practice summary is incomplete, mislabeled or duplicated")
                seen.add(key)
                episode = _archive_episode(unit, condition, seal, ep, frames, size)
            except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError) as exc:
                audit["unusable_episodes"] += 1
                audit["unusable_rows"] += n
                rejected.append({"condition": condition, "episode_id": ep["episode_id"], "reason": str(exc)})
                continue
            audit["usable_episodes"] += 1
            audit["usable_rows"] += n
            yield episode


class _CameraBackend(CreativityBackend):
    def _camera(self, eye, target, up):
        # Read visibility from the same renderer invocation as the RGB, not a center ray or the reset layout.
        p, cfg = self._p, self.config
        view = p.computeViewMatrix(eye, target, up)
        projection = p.computeProjectionMatrixFOV(vertical_fov_deg(cfg.horizontal_fov_deg, cfg.width, cfg.height),
                                                  cfg.width / cfg.height, .015, 8.)
        _, _, rgba, _, mask = p.getCameraImage(cfg.width, cfg.height, viewMatrix=view, projectionMatrix=projection,
                                               renderer=p.ER_TINY_RENDERER, physicsClientId=self.client_id)
        self.ball_visible = bool(np.any(np.asarray(mask) == self.target_id))
        return np.asarray(rgba, dtype=np.uint8).reshape(cfg.height, cfg.width, 4)[:, :, :3].copy()


def _sim_config(difficulty, size):
    if isinstance(difficulty, bool) or not 0. <= difficulty <= 1.:
        raise ValueError("difficulty must be in [0, 1]")
    lo, hi = 512., 1536.
    for _ in range(48):
        mid = (lo + hi) / 2
        if layout_difficulty(mid) < difficulty:
            lo = mid
        else:
            hi = mid
    exposure = 1536. if difficulty == 1. else (lo if difficulty == 0. else (lo + hi) / 2)
    width, height = _size(size)
    cfg = simulator_config(base=SimulatorConfig(control_interval_s=1., deadline_s=20., width=width,
                                                 height=height, realtime=False))
    return cfg, exposure


def _script(cal, maneuver_seed, variation):
    # Values are fractions of signed drive, steering range, pan range and upward tilt range.
    rng = np.random.default_rng(maneuver_seed)
    side = int(rng.choice((-1, 1)))
    straight = (1., 0., 0., 0.)
    back = (-1., 0., 0., 0.)
    arc = (1., side * .8, 0., 0.)
    counter = (1., -side * .8, 0., 0.)
    library = {
        "straight": [(14, straight), (3, back), (3, straight)],
        "left": [(3, straight), (6, (1., -.8, 0., 0.)), (4, back), (7, straight)],
        "right": [(3, straight), (6, (1., .8, 0., 0.)), (4, back), (7, straight)],
        "reverse": [(7, straight), (5, back), (4, arc), (4, back)],
        "turn_return": [(4, straight), (3, arc), (3, counter), (4, straight), (3, back), (3, straight)],
        "camera": [(4, straight), (3, (1., 0., side * .65, .15)), (3, (1., 0., -side * .65, .35)),
                   (2, (0., 0., side * .4, 0.)), (4, back), (4, straight)],
    }
    maneuver = str(rng.choice(tuple(library))) if variation == "mixed" else variation
    if maneuver not in library:
        raise ValueError(f"unknown scripted maneuver {variation!r}")
    controls = []
    for count, (drive, steer, pan, tilt) in library[maneuver]:
        speed = cal.forward_limit_mps if drive >= 0 else cal.reverse_limit_mps
        controls.extend([Control(pan * cal.pan_limit_rad, cal.tilt_neutral_rad + tilt * cal.tilt_up_range_rad,
                                 steer * cal.steering_limit_rad, drive * speed)] * count)
    return maneuver, controls


def _labels(sim):
    p, cid = sim._p, sim.client_id
    position, orientation = p.getBasePositionAndOrientation(sim.vehicle_id, physicsClientId=cid)
    yaw = p.getEulerFromQuaternion(orientation)[2]
    x, y = position[:2]
    tx, ty = sim._layout["target"]
    distance = math.hypot(tx - x, ty - y)
    angle = math.atan2(ty - y, tx - x) - yaw
    bearing = math.atan2(math.sin(angle), math.cos(angle))
    points = p.getClosestPoints(sim.vehicle_id, sim.obstacle_id, 8., physicsClientId=cid)
    clearance = max(0., min(point[8] for point in points)) if points else math.nan
    path = {"start": (x, y), "target": (tx, ty), "obstacle": sim._layout["obstacle"]}
    blocked = direct_path_blocked(path, clearance_m=0.) if distance else False
    return (bearing, distance, clearance, blocked, yaw), (x, y)


def simulated_episode(seed, difficulty, maneuver_seed, *, size=IMAGE_SIZE, variation="mixed"):
    """Accelerated Category A with 1 s scripted commitments, no policy or rewards.

    Size is (width, height). Named variations: straight, left, right, reverse,
    turn_return, camera; mixed chooses a script using only the maneuver seed.
    Geometry is frame aligned; contact means unsafe wall/barrier contact at
    any physics tick in the interval, and visible means a rendered ball pixel.
    """
    cfg, exposure = _sim_config(difficulty, size)
    maneuver, controls = _script(cfg.calibration, maneuver_seed, variation)
    rgb, action, dt, geometry, visible, contact, segments = [], [], [], [], [], [], []
    total_distance = stalled = unsafe_seconds = 0.
    with _CameraBackend(cfg, run_id="plan23-script", practice=True) as sim:
        def record(observation):
            rgb.append(np.frombuffer(observation.rgb, dtype=np.uint8).reshape(cfg.height, cfg.width, 3))
            label, xy = _labels(sim)
            geometry.append(label)
            visible.append(sim.ball_visible)
            return xy

        obs = sim.reset(seed=seed, exposure_intervals=exposure)
        position = record(obs)
        for control in controls:
            start = obs.capture_time_s
            step = sim.step(control, training=False)
            if not step.receipt.accepted:
                raise RuntimeError(f"calibrated simulator command rejected: {step.receipt.safety_status}")
            obs = step.observation
            end = obs.capture_time_s
            if not (start < end <= step.receipt.execution_deadline_s + _CLOCK_TOL):
                raise RuntimeError("scripted command does not cover the capture interval")
            dt.append(end - start)
            # Each script command takes effect at capture time and lasts through the next capture.
            executed = _control_vector(asdict(step.receipt.executed_controls)).tolist()
            action.append(executed)
            segments.append([{"start_time": start, "end_time": end, "executed": executed,
                              "source": "accepted_command"}])
            unsafe = step.timing["unsafe_contact_s"]
            contact.append(unsafe > 0.)
            unsafe_seconds += unsafe
            xy = record(obs)
            distance = math.dist(xy, position)
            total_distance += distance
            if abs(executed[3]) > .04 and distance / dt[-1] < .02:
                stalled += dt[-1]
            position = xy
            if step.terminated or step.truncated:
                break
        stats = sim.diagnostics()
    separation = stats["first_contact_to_separation_s"]
    return _episode(rgb, action, dt, geometry, contact=contact, visible=visible, seed=seed,
                    difficulty=float(difficulty), source="sim", terminal=step.terminated,
                    episode_id=f"sim:{seed}:{float(difficulty):.17g}:{maneuver_seed}:{variation}", maneuver=maneuver,
                    metadata={"maneuver_seed": int(maneuver_seed), "variation": variation,
                              "end_reason": step.end_reason, "simulated_seconds": math.fsum(dt),
                              "mixed": [False] * len(dt), "fallback": [False] * len(dt), "segments": segments,
                              "start_side": int(np.sign(stats["layout"]["start"][1])),
                              "all_straight_approaches_blocked": stats["layout"]["curriculum"]["all_straight_approaches_blocked"],
                              "observed_path_m": total_distance, "stalled_seconds": stalled,
                              "contact_seconds": unsafe_seconds,
                              "first_contact_to_separation_s": separation if separation >= 0. else None})


def probe_contact(seed, difficulty, maneuver_seed, frame, *, size=IMAGE_SIZE, variation="mixed"):
    """Replay one scripted prefix, fork its snapshot, and label a 3 s forward probe.

    Uses fixed camera, zero steering, and calibrated maximum forward drive.
    Return None for an initially contacting or terminal state, an uncaptured
    frame, or a short horizon without an observed unsafe contact. This CPU
    replay is for selected probe labels only, never for archive or training.
    """
    if type(frame) is not int or frame < 0:
        raise ValueError("frame must be a nonnegative capture index")
    cfg, exposure = _sim_config(difficulty, size)
    _, controls = _script(cfg.calibration, maneuver_seed, variation)
    if frame > len(controls):
        return None
    with _CameraBackend(cfg, run_id="plan23-script", practice=True) as sim:
        obs = sim.reset(seed=seed, exposure_intervals=exposure)
        for control in controls[:frame]:
            step = sim.step(control, training=False)
            if step.terminated or step.truncated:
                return None
            obs = step.observation
        if any(sim._physics_contacts()):
            return None
        snapshot = sim.snapshot()
    camera = obs.executed_controls
    drive = Control(camera.pan_rad, camera.tilt_rad, 0., cfg.calibration.forward_limit_mps)
    with CreativityBackend.from_snapshot(snapshot) as branch:
        start = branch.time_s
        for _ in range(3):
            step = branch.step(drive, training=False)
            if step.timing["unsafe_contact_s"] > 0.:
                return True
            if step.terminated or step.truncated:
                break
        return False if _close(branch.time_s - start, 3.) else None


def pack(episodes):
    """Concatenate whole episodes; frame and transition offsets are exclusive-end pointers.

    Optional labels absent from some episodes get a false placeholder and an
    explicit *_known mask. Only TRAIN_FIELDS are model inputs.
    """
    episodes = list(episodes)
    if not episodes:
        raise ValueError("cannot pack an empty episode collection")
    shape = episodes[0]["rgb"].shape[1:]
    lengths, metadata = [], []
    for episode in episodes:
        n = len(episode["dt"])
        specs = {"rgb": ((n + 1, *shape), np.uint8), "action": ((n, 4), np.float32),
                 "dt": ((n,), np.float32), "geometry": ((n + 1, 5), np.float32)}
        for key, count in (("contact", n), ("visible", n + 1)):
            if key in episode:
                specs[key] = ((count,), np.bool_)
        if n <= 0 or len(shape) != 3 or shape[-1] != 3 or min(shape) < 1:
            raise ValueError("expected nonempty HWC RGB episodes")
        for key, (expected, dtype) in specs.items():
            if episode[key].shape != expected or episode[key].dtype != dtype:
                raise ValueError(f"incompatible episode {key} shape or dtype")
        if (not np.isfinite(episode["dt"]).all() or not (episode["dt"] > 0).all()
                or not np.isfinite(episode["action"]).all() or np.isinf(episode["geometry"]).any()):
            raise ValueError("invalid elapsed time, action or geometry")
        lengths.append(n)
        metadata.append({**episode.get("metadata", {}), **{k: episode[k] for k in
                         ("seed", "difficulty", "source", "terminal", "episode_id", "maneuver") if k in episode}})
    packed = {key: np.concatenate([e[key] for e in episodes]) for key in (*TRAIN_FIELDS, "geometry")}
    packed["transition_offsets"] = np.cumsum([0, *lengths], dtype=np.int64)
    packed["frame_offsets"] = np.cumsum([0, *(n + 1 for n in lengths)], dtype=np.int64)
    for key, extra in (("contact", 0), ("visible", 1)):
        known = [key in episode for episode in episodes]
        if any(known):
            packed[key] = np.concatenate([e[key] if present else np.zeros(n + extra, dtype=bool)
                                          for e, n, present in zip(episodes, lengths, known)])
            if not all(known):
                packed[key + "_known"] = np.repeat(known, [n + extra for n in lengths])
    packed["metadata"] = metadata
    return packed
