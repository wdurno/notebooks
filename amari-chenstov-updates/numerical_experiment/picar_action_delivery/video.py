"""Explicit Fix12 media producer with causal, separate runtime overlays.

The historical renderer's encoding/validation path is reused with a private
function globals dictionary. No process-wide monkeypatch, learner import, live
rollout or notebook-time rendering is needed. All writes target a new unit.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from types import FunctionType

from numerical_experiment.picar_coaching import video as legacy


VERSION = "plan19-fix12-recording-v1"
ROW_KEYS = legacy.ROW_KEYS | {"prediction", "runtime", "job_id", "command_id", "decision_id",
    "prediction_age_s", "capture_time_s", "discard_reason", "stop_reason", "runtime_status"}
EPISODE_KEYS = {"success", "n", "layout", "environment", "evaluation", "difficulty", "difficulty_start",
    "difficulty_end", "task_return", "guidance_return", "raw_return", "coded_return", "end_reason",
    "compliance", "coaching_windows", "coaching_audits", "coach_audits", "initial_frame_ref",
    "initial_frame_time", "raw_stage_rewards", "task_stage_rewards", "guidance_stage_rewards",
    "coded_stage_rewards", "protocol", "adherence_enabled", "reward_mode", "compliance_raw_magnitude",
    "prediction_jobs", "runtime_events", "original_source"}
_renderer_factory = legacy._renderer_factory


def _identity(episode, condition, phase, checkpoint):
    if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value)
           for value in (condition, phase)):
        raise ValueError("bounded condition/phase labels required")
    if not isinstance(episode.get("episode_id"), str) or not episode["episode_id"]:
        raise ValueError("stable episode_id required")
    return {"version": VERSION, "condition": condition, "phase": phase, "checkpoint": checkpoint,
            "episode_id": episode["episode_id"], "seed": episode.get("seed")}


def _stem(identity):
    return "fix12-" + hashlib.sha256(legacy._bytes(identity)).hexdigest()[:24]


def save_episode(store, episode, *, condition, phase, checkpoint):
    """Preserve original cameras/states and causal telemetry, never old media.

    Rows retain compact runtime metadata even if their prediction was unused.
    Pixel references and hashes of *unchanged* snapshots seal original evidence.
    """
    root = legacy._writable(store)
    episode = legacy._media_episode(store, episode)
    rows, frames = episode.get("rows", []), episode.get("frames", [])
    if (not isinstance(rows, list) or not isinstance(frames, list) or len(rows) != len(frames)
            or len(rows) > legacy.MAX_FRAMES):
        raise ValueError("one bounded original snapshot per camera row required")
    compact = [{key: legacy._plain(value) for key, value in row.items() if key in ROW_KEYS} for row in rows]
    if any(not isinstance(row.get("frame_ref"), str) for row in compact):
        raise ValueError("every original row requires frame_ref")
    identity = _identity(episode, condition, phase, checkpoint)
    timeline = legacy._timeline(episode)
    strips = legacy._cue_strips(compact, timeline)
    for index, strip in enumerate(strips):
        strip["path"] = f"coaching_media/{_stem(identity)}.cue-{index:04d}.png"
    provenance = {"camera_frame_refs": [row["frame_ref"] for row in compact],
        "state_sha256": [hashlib.sha256(legacy._bytes(frame)).hexdigest() for frame in frames],
        "original_source": episode.get("original_source")}
    payload = {"schema_version": 1, "identity": identity, "frames": legacy._plain(frames),
        "rows": compact, "coaching_timeline": timeline, "cue_strips": strips,
        "provenance": provenance,
        "episode": {key: legacy._plain(episode[key]) for key in EPISODE_KEYS if key in episode}}
    data = legacy._bytes(payload)
    if len(data) > legacy.MAX_SOURCE_BYTES:
        raise ValueError("episode source JSON exceeds size bound")
    path = root/"coaching_media"/(_stem(identity)+".episode.json")
    legacy._publish_bytes(store, path, data)
    for strip in strips:
        legacy._save_cue_strip(store, strip)
    return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(data).hexdigest(),
        "schema_version": 1, "camera_frames": len(rows), "snapshots": len(frames), "cue_strips": len(strips)}


def load_saved_episode(store, source):
    path = legacy._safe(store.root, Path(store.root)/source["path"])
    if not path.is_file() or path.stat().st_size > legacy.MAX_SOURCE_BYTES or legacy._digest(path) != source["sha256"]:
        raise ValueError("saved episode source is missing or changed")
    value = json.loads(path.read_bytes())
    if value.get("schema_version") != 1 or value.get("identity", {}).get("version") != VERSION:
        raise ValueError("incompatible Fix12 saved episode source")
    provenance = value["provenance"]
    if (provenance["camera_frame_refs"] != [row["frame_ref"] for row in value["rows"]]
            or provenance["state_sha256"] != [hashlib.sha256(legacy._bytes(frame)).hexdigest()
                                             for frame in value["frames"]]):
        raise ValueError("original camera/state provenance differs")
    return {**value["episode"], "episode_id": value["identity"]["episode_id"],
        "seed": value["identity"]["seed"], "frames": value["frames"], "rows": value["rows"],
        "coaching_timeline": value["coaching_timeline"]}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _cues_at(episode, at):
    """Resolve publication/withdrawal without tying cues to accepted actions."""
    cues = {}
    for event in legacy._timeline(episode):
        available = legacy._event_time(event)
        if available is None or available > at:
            continue
        kind = event.get("kind", event.get("event", "instruction"))
        target = event.get("target_id", event.get("instruction_id"))
        if kind in ("completed", "expired", "superseded", "cancelled", "interrupted"):
            if target in cues:
                status = kind
                if kind == "interrupted":
                    status = next((s for s in ("expired", "superseded", "cancelled")
                                   if event.get("text", "").startswith("Guidance "+s+":")), kind)
                cues[target].update(status=status, ended_at_s=available)
            continue
        if kind not in ("instruction", "correction", "operator_instruction", "issued", "new", "active"):
            continue
        identity = event.get("instruction_id", event.get("event_id", f"unnamed-{len(cues)}"))
        cue = {**event, "instruction_id": identity, "available_at_s": available}
        end = event.get("ended_at_s", event.get("completed_at_s", event.get("completed_at")))
        status = event.get("status", "active")
        if status in ("completed", "expired", "superseded", "cancelled") and (end is None or at < end):
            status = "active"  # Future final status must not leak backwards.
        expiry = event.get("expires_at_s", event.get("expires_at"))
        if _number(expiry) and at >= expiry:
            status = "expired"
        elif _number(end) and at >= end and status == "active":
            status = "expired"
        cue["status"] = status
        cues[identity] = cue
    # Windows carry per-decision expiries absent from some old ledger events.
    for window in episode.get("coaching_windows", []):
        for entry in window.get("instructions", []):
            cue = cues.get(entry["instruction_id"])
            if cue is None:
                continue
            ends = [value for value in (entry.get("ended_at_s"), window.get("closed_at_s"),
                                        window.get("scheduled_end_s")) if _number(value)]
            if ends and at >= min(ends):
                cue["status"] = (entry.get("status") if entry.get("status") in
                    ("completed", "expired", "superseded", "cancelled") else "expired")
    return list(cues.values())


def _accepted_cue_commands(episode, cue, at):
    result = []
    for row in episode.get("rows", []):
        receipt = row.get("receipt") or {}
        received, generated = receipt.get("received_at_s"), row.get("generated_at")
        if (not receipt.get("accepted") or row.get("fallback") or row.get("action") is None
                or cue["instruction_id"] not in row.get("instruction_ids_seen", [])
                or not _number(received) or received > at
                or not _number(generated) or generated < cue["available_at_s"]
                or received < generated):
            continue
        result.append(receipt.get("sequence_id", row.get("command_id", "unavailable")))
    return result


def _prediction_at(episode, row, at):
    prediction = dict(row.get("prediction") or {})
    if not prediction:
        delivery = (row.get("timing") or {}).get("delivery") or {}
        if delivery:
            prediction = {**delivery, "status": delivery.get("job_status"),
                "controls": delivery.get("policy_controls"), "discard_reason": delivery.get("job_reason")}
    if not prediction:
        jobs = [job for job in episode.get("prediction_jobs", [])
                if job.get("job_id") == row.get("job_id") and row.get("job_id") is not None]
        if jobs:
            prediction = dict(jobs[-1])
    captured = prediction.get("capture_time_s", prediction.get("captured_at_s", row.get("generated_at")))
    age = max(0., at-captured) if _number(captured) else row.get("prediction_age_s")
    status = prediction.get("status")
    finished = prediction.get("finished_at_s", row.get("inference_finished_at_s"))
    if _number(finished) and at < finished:
        status = "pending"
        prediction.pop("controls", None)
        prediction.pop("requested_controls", None)
    fallback = row.get("fallback")
    if status is None:
        status = ("pending" if fallback == "inference_pending" else "discarded" if fallback in
                  ("inference_expired", "prediction_stale", "stale_session_prediction") else
                  "accepted" if row.get("action") is not None and not fallback else "not recorded")
    if status == "accepted" and (row.get("receipt") or {}).get("accepted") is False:
        status = "rejected"
    received = (row.get("receipt") or {}).get("received_at_s", row.get("start_time"))
    if _number(received) and at < received:
        status = "pending"
    if _number(captured) and at < captured:
        status = "not yet captured"
    if status in ("pending", "not yet captured"):
        prediction.pop("controls", None)
        prediction.pop("requested_controls", None)
    return prediction, status, age


def _overlay_lines(episode, row, at, *, condition, phase, checkpoint, selection):
    """As-of issue/decision/execution facts; acceptance is not compliance."""
    cues = _cues_at(episode, at)
    latest = max(cues, key=lambda c: c["available_at_s"], default=None)
    current = latest if latest and latest["status"] in ("active", "issued", "new") else None
    fmt = legacy._format
    lines = [f"{condition} | {phase} | episode={episode['episode_id']} | checkpoint={checkpoint} | {selection}",
             f"Original camera + saved top-down at physical t={at:.3f}s | overlays: reader-only",
             "Coach instruction: "+(str(current.get("text", current.get("instruction")))
                                     if current else "No current guidance")]
    if latest:
        commands = _accepted_cue_commands(episode, latest, at)
        usage = ("seen by accepted command IDs="+fmt(commands) if commands else
                 "issued but no accepted policy command as of this time")
        lines.append(f"Instruction ID={latest['instruction_id']} | status={latest['status']} | "
                     f"issued={latest.get('issued_at_s', latest['available_at_s'])}s | {usage}")
        if current is None:
            lines.append("Last issued coach text (not current): "+str(latest.get("text", "unavailable")))
    prediction, status, age = _prediction_at(episode, row, at)
    accepted = row.get("action") is not None and not row.get("fallback")
    controls = prediction.get("controls", prediction.get("requested_controls"))
    if controls is None and accepted and status == "accepted":
        controls = row.get("requested_controls", row.get("requested_control"))
    lines.append(f"Policy command: {status} | controls={fmt(controls)} | age={fmt(age)}s | "
                 f"job={fmt(prediction.get('job_id', row.get('job_id')))} | "
                 f"instruction IDs seen={fmt(prediction.get('instruction_ids_seen', row.get('instruction_ids_seen', [])))}")
    if _number(prediction.get("job_age_seconds")):
        lines.append("Decision service age at dispatch (wall clock): "+fmt(prediction["job_age_seconds"])+"s")
    receipt = row.get("receipt") or {}
    reason = row.get("stop_reason", row.get("fallback")) or receipt.get("safety_status", "unavailable")
    executed = row.get("executed_controls", row.get("executed_control", receipt.get("executed_controls")))
    segments = [segment for segment in row.get("execution_segments", [])
                if segment["start_time"] <= at and segment["end_time"] >= at]
    if segments:
        segment = max(segments, key=lambda value: value["start_time"])
        executed = segment["executed"]
        if segment["source"] != "accepted_command":
            reason = segment["source"]
    received = receipt.get("received_at_s", row.get("start_time"))
    if _number(received) and at < received:
        executed, reason = None, "receipt not yet available"
    lines.append(f"Executed control / runtime status: {fmt(executed)} | reason={reason} | "
                 f"command ID={fmt(receipt.get('sequence_id', row.get('command_id')))} | "
                 f"accepted={fmt(receipt.get('accepted'))}")
    discard = prediction.get("discard_reason", row.get("discard_reason"))
    if discard and status == "discarded":
        lines.append("Prediction discard reason: "+str(discard))
    compliance, parts = legacy._labels_for_row(episode, row)
    if at+1e-8 >= legacy._row_time(row):
        lines.append("RETROSPECTIVE reward parts: "+fmt(parts))
        if not legacy._task_only(episode) and compliance is not None:
            lines.append("RETROSPECTIVE adherence judgment: "+fmt(compliance))
    return lines


subtitle_lines = _overlay_lines
overlay_lines = _overlay_lines


def _producer_digest(path):
    if Path(path).resolve() == Path(__file__).resolve():
        return hashlib.sha256((legacy._digest(__file__)+legacy._digest(legacy.__file__)).encode()).hexdigest()
    return legacy._digest(path)


def render_video(store, episode, *, condition, phase, checkpoint, selection="preselected",
                 fps=5., panel_size=(480, 360), sync_tolerance_s=.001):
    """Encode explicitly into a new writable unit using the legacy renderer.

    FunctionType changes global *lookup scope*, not historical module globals.
    Both producers and the extended source are hashed in the durable receipt.
    A sealed unit is refused even when its video already exists.
    """
    scope = {**vars(legacy), "__file__": __file__, "_identity": _identity, "_stem": _stem,
        "save_episode": save_episode, "subtitle_lines": _overlay_lines,
        "_digest": _producer_digest, "_renderer_factory": _renderer_factory}
    renderer = FunctionType(legacy.render_video.__code__, scope, "fix12_render_video")
    return renderer(store, episode, condition=condition, phase=phase, checkpoint=checkpoint,
        selection=selection, fps=fps, panel_size=panel_size, sync_tolerance_s=sync_tolerance_s)


class _OriginalFramesStore:
    def __init__(self, destination, source):
        self.destination = destination
        self.frames = source.frames

    def __getattr__(self, name):
        return getattr(self.destination, name)


def render_saved_video(store, source_store, source, **kwargs):
    """Derive overlays explicitly; source pixels/states/receipts stay untouched.

    ``store`` must be a different new unit. Camera reads use the original
    content-addressed FrameStore, while every write is delegated to ``store``.
    No video is rendered by any loader or report/notebook path.
    """
    destination, original = legacy._writable(store), Path(source_store.root).absolute()
    if destination == original or destination.is_relative_to(original):
        raise ValueError("derived media requires a different new unit")
    path = legacy._safe(original, original/source["path"])
    if not path.is_file() or path.stat().st_size > legacy.MAX_SOURCE_BYTES or legacy._digest(path) != source["sha256"]:
        raise ValueError("original episode source is missing or changed")
    identity = json.loads(path.read_bytes()).get("identity", {})
    loader = load_saved_episode if identity.get("version") == VERSION else legacy.load_saved_episode
    episode = loader(source_store, source)
    episode["original_source"] = {"descriptor": dict(source), "identity": identity}
    return render_video(_OriginalFramesStore(store, source_store), episode, **kwargs)


persist_episode = save_episode
