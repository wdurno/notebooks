"""Phase 1C rollout adapter: privilege is confined to teaching and scoring."""

from dataclasses import asdict, replace
import math
from time import perf_counter

import numpy as np

from src.robotics.curriculum import BARRIER_HALF_LENGTH, BARRIER_HALF_WIDTH
from src.robotics.protocol import RobotCommand

from . import foundation as visual, teacher as t


def correction_trigger(measured, pose, scene, choice, proposal, supervisor):
    """Nominate an intervention before a plausible error, not after contact."""
    if measured.timed_out or measured.unsafe_contact or measured.target_contact:
        return False
    if scene.task == "stop":
        low, high = t.STOP_BANDS[choice]
        reach = max(0., proposal.drive_mps, measured.speed_mps) + .04
        if low <= measured.clearance_m <= high + reach:
            return abs(proposal.drive_mps - supervisor.drive_mps) >= .035
        return False
    x, y, yaw = pose
    ox, oy = scene.obstacle
    side = 1 if choice == "left" else -1
    slab_ahead = 0 <= ox - BARRIER_HALF_LENGTH + .15 - x <= 1.05
    tight_approach = side * (y + .35 * math.sin(yaw) - oy) < BARRIER_HALF_WIDTH + .23
    return (slab_ahead and tight_approach
            and abs(proposal.steering_rad - supervisor.steering_rad) >= .08)


def scene_for(seed, task, index, bank):
    # A third, wider layout distribution is held separately from both fitted sources.
    family = int(index % 2) if bank == "collect" else int((index // 2) % 2)
    scene = t.layout(seed, task, family=family, mirrored=(index // 2) % 2 == 1)
    if bank == "qualification":
        scene = replace(scene, shade=.67 + .09 * (index % 3), light=.31 + .06 * (index % 4),
                        start=(scene.start[0] + .07, scene.start[1]),
                        target=(scene.target[0] - .08, scene.target[1]),
                        obstacle=(scene.obstacle[0] - .07, scene.obstacle[1]))
    return scene


def rollout(scene, choice, *, policy=None, coaching=False, delay_s=0, capture_media=False):
    if coaching and policy is None:
        raise ValueError("Targeted correction requires a student rollout")
    rows, labeled, act_times, frames = [], [], [], []
    takeover = None
    with t.environment(scene.task, scene) as sim:
        obs = sim.reset(seed=scene.seed)
        lag = round(delay_s / sim.config.physics_dt_s)
        slot = round(sim.config.control_interval_s / sim.config.physics_dt_s)
        if not 0 <= lag < slot:
            raise ValueError("Delay must leave room for execution")
        while not t.common_outcome(sim.measurements()).complete:
            measured = sim.measurements()
            if measured.timed_out or measured.target_contact or measured.unsafe_contact:
                break
            tick = len(rows)
            if capture_media:
                frames.append((np.frombuffer(obs.rgb, dtype=np.uint8).reshape(obs.height, obs.width, 3),
                               sim.render_topdown()))
            teach = None
            if policy is None:
                control = t.command(sim.teacher_state(), choice)
            else:
                started = perf_counter()
                proposal = policy(obs, choice)
                act_times.append(perf_counter() - started)
                control = proposal
                if coaching:
                    state = sim.teacher_state()
                    teach = t.command(state, choice)
                    if takeover is None and correction_trigger(measured, state.pose, scene, choice, proposal, teach):
                        takeover = tick
                    if takeover is not None:
                        control = teach
            t.action_weights(control, sim.config.calibration)
            if lag:
                sim.advance(lag, training=False, capture=False)
                after_wait = sim.measurements()
                if (after_wait.timed_out or after_wait.unsafe_contact or after_wait.target_contact
                        or t.common_outcome(after_wait).complete):
                    break
                duration = (slot - lag) * sim.config.physics_dt_s
                receipt = sim.command(RobotCommand(sim.run_id, sim.session_id, tick + 1,
                                                    obs.observation_id, control, sim.time_s, duration,
                                                    sim.time_s + duration))
                step = sim.advance(slot - lag, training=False)
            else:
                step = sim.step(control, training=False)
                receipt = step.receipt
            if receipt is None or not receipt.accepted:
                raise RuntimeError("Invalid command in Phase 1C")
            rows.append((obs, receipt.executed_controls))
            labeled.append(policy is None or takeover is not None)
            obs = step.observation
        measured = sim.measurements()
        scored = asdict(t.private_score(measured, choice))
        summary = {**asdict(measured), **scored, "choice": choice, "intervals": len(rows),
                   "takeover": takeover, "teacher_labels": sum(labeled),
                   "service_s": act_times, "delay_s": lag * sim.config.physics_dt_s}
        return summary, rows, labeled, frames


def pack(samples):
    arrays = visual.pack([(choice, rows) for choice, rows, _ in samples])
    arrays["labeled"] = np.concatenate([np.array(flags, dtype=bool) for _, _, flags in samples])
    if len(arrays["labeled"]) != len(arrays["choice"]):
        raise ValueError("Demonstration labels do not align with the history")
    return arrays


def write_clip(path, frames, choice):
    from PIL import Image, ImageDraw

    images = []
    for i, (front, top) in enumerate(frames):
        h, w = front.shape[:2]
        picture = Image.new("RGB", (w * 2, h + 18), (23, 28, 32))
        picture.paste(Image.fromarray(front), (0, 18))
        picture.paste(Image.fromarray(top), (w, 18))
        ImageDraw.Draw(picture).text((4, 3), f"{choice.title()} | {i} s | camera and top-down", fill="white")
        images.append(picture)
    images[0].save(path, save_all=True, append_images=images[1:], duration=650, loop=0)


def qualification(counts, *, min_trials=50, overall=.9, per_choice=.8):
    if set(counts) != set(visual.CHOICES) or any(n < min_trials for _, n in counts.values()):
        return False
    rates = [k / n for k, n in counts.values()]
    return min(rates) >= per_choice and sum(rates) / len(rates) >= overall
