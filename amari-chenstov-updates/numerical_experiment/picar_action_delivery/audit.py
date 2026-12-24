"""12A saved-evidence reduction. No checkpoint loading, media decoding or simulation.

Only original ``units/*/coaching_media/*.episode.json`` files are visited.
Transaction snapshots, content-addressed blobs and derived media are not scanned.
The bounded selection is diagnostic, not an unbiased full-campaign estimator.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

from .report import _children, _json, _number, _read, _require, _safe


VERSION = "plan19-phase3-fix12-saved-audit-v1"
MAX_SOURCE_BYTES, MAX_TOTAL_BYTES = 32 * 1024**2, 512 * 1024**2
MAX_SUMMARY_BYTES, MAX_NODES = 64 * 1024**2, 2_000_000
MAX_EPISODES, MAX_PER_UNIT, MAX_MEDIA_ENTRIES = 2048, 12, 20_000
MAX_AUDIT_ROWS, MAX_EPISODE_ROWS = 100_000, 1000
MAX_UNITS, MAX_ROOTS = 128, 4
STOP_EPSILON_MPS = 0.001
_TIMING = {"inference_pending": "waiting_for_inference", "inference_expired": "discarded_late_prediction",
           "prediction_stale": "discarded_stale_prediction", "stale_session_prediction": "discarded_stale_prediction"}


def _controls(value):
    if isinstance(value, dict):
        value = value.get("drive_mps")
    elif isinstance(value, list) and len(value) == 4:
        value = value[3]  # Saved Control order: pan, tilt, steering, drive.
    return float(value) if _number(value) else None


def _reason(row, source="accepted_command"):
    if source in ("expired", "command_expired", "command_expiry", "watchdog", "watchdog_expiry", "expiry_neutral"):
        return "command_expiry"
    if source not in ("accepted_command", "policy", "coach"):
        return "backend_safety"
    fallback = row.get("fallback", row.get("fallback_reason"))
    if fallback == "startup":
        return "startup_neutral"
    if fallback in _TIMING:
        return _TIMING[fallback]
    if fallback:
        return "backend_safety"
    receipt = row.get("receipt", {})
    if receipt.get("accepted") is False or receipt.get("safety_status", "executing") not in ("executing", "accepted", "ok"):
        return "backend_safety"
    return "coach" if source == "coach" or row.get("control_source") == "coach" else "policy"


def _state(reason, drive, row):
    if drive is None:
        return "unknown"
    if abs(drive) > STOP_EPSILON_MPS:
        return "moving"
    if reason == "startup_neutral":
        return "startup"
    if reason not in ("policy", "coach"):
        return "runtime_stop" if reason != "unknown" else "unknown"
    # An issued stop cue alone cannot establish an executed coach stop.
    if reason == "coach":
        return "coach_stop"
    if row.get("action") is not None and row.get("receipt", {}).get("accepted") is True:
        return "policy_stop"
    return "unknown"


def _history(row):
    value = row.get("history_length", row.get("timing", {}).get("history_length"))
    return value if type(value) is int and 1 <= value <= 4 else None


def _phase(config, identity):
    operation, settings = config.get("operation"), config.get("settings", {})
    if operation == "collection":
        return "teacher_collection"
    return settings.get("phase", identity.get("phase", "unknown"))


def _reduce(payload, metadata):
    _require(payload.get("schema_version") == 1 and isinstance(payload.get("identity"), dict)
             and isinstance(payload.get("episode"), dict), "incompatible saved episode schema")
    rows, episode, identity = payload.get("rows"), payload["episode"], payload["identity"]
    _require(isinstance(rows, list) and len(rows) <= MAX_EPISODE_ROWS
             and all(isinstance(row, dict) for row in rows), "episode row bound exceeded")
    _require(isinstance(identity.get("episode_id"), str), "missing original episode ID")
    settings = metadata["config"].get("settings", {})
    phase = _phase(metadata["config"], identity)
    difficulty = episode.get("difficulty", episode.get("difficulty_start"))
    environment = episode.get("environment") or ("initial_A" if difficulty == 0 else "final_A" if difficulty == 1
                                                    else "medium_A" if _number(difficulty) else "unknown")
    common = {"source_root": metadata["source_root"], "unit": metadata["unit"], "phase": phase,
              "condition": settings.get("condition", identity.get("condition", "teacher")),
              "replica": settings.get("replica"), "environment": environment,
              "checkpoint": identity.get("checkpoint"), "episode_id": identity["episode_id"],
              "seed": identity.get("seed"), "source_path": metadata["path"]}
    intervals, latency, durations, cues = [], [], [], []
    command_rows, end, interval_end = [], 0., 0.
    fallback_rows, missing_rewards, fabricated, accepted, longest, streak = 0, 0, 0, 0, 0, 0
    fallback_reward = 0.
    seen_jobs, seen_commands = set(), set()
    for index, row in enumerate(rows):
        timing, receipt = row.get("timing", {}), row.get("receipt", {})
        _require(isinstance(timing, dict) and isinstance(receipt, dict), "invalid timing/receipt")
        elapsed = row.get("elapsed", timing.get("elapsed_s"))
        next_end = row.get("end_time", row.get("time_s"))
        _require(_number(next_end) and next_end >= end and _number(elapsed) and elapsed >= 0,
                 "invalid/regressing physical episode time")
        reason = _reason(row)
        fallback = reason not in ("policy", "coach")
        nonstartup = reason != "startup_neutral"
        is_timing = reason in set(_TIMING.values())
        streak = streak + 1 if is_timing else 0
        longest = max(longest, streak)
        if fallback:
            fallback_rows += 1
            fabricated += row.get("action") is not None
            reward = row.get("reward_parts", {}).get("task", row.get("task_reward"))
            missing_rewards += not _number(reward)
            if _number(reward):
                fallback_reward += reward
        policy_accepted = not fallback and row.get("action") is not None and receipt.get("accepted") is True
        command = receipt.get("sequence_id", row.get("id", index))
        if policy_accepted and command not in seen_commands:
            accepted += 1
            seen_commands.add(command)
        at = receipt.get("received_at_s", row.get("start_time"))
        if _number(at):
            command_rows.append((at, row))
        history = _history(row)
        intervals.append({**common, "interval": index, "elapsed_s": end, "elapsed_bucket_s": int(end // 5) * 5,
                          "history_length": history, "reason": reason, "nonstartup": nonstartup,
                          "policy_accepted": policy_accepted, "physical_seconds": elapsed})
        seconds = timing.get("inference_seconds")
        job = row.get("inference_job_id", row.get("job_id"))
        # Legacy zero denotes no completed job, not a zero-latency sample. Pending
        # and expired intervals may describe the same job; never sum them as jobs.
        if _number(seconds) and seconds > 0 and (job is None or job not in seen_jobs):
            if job is not None:
                seen_jobs.add(job)
            latency.append({**common, "interval": index, "elapsed_s": end, "elapsed_bucket_s": int(end // 5) * 5,
                            "history_length": history, "inference_seconds": seconds,
                            "model_lease_wait_s": timing.get("model_lease_wait_s"),
                            "job_id": job, "job_identity_verified": job is not None,
                            "status": "accepted" if policy_accepted else "discarded" if is_timing else "unknown"})
        segments = row.get("execution_segments", [])
        _require(isinstance(segments, list) and len(segments) <= MAX_EPISODE_ROWS, "execution segment bound exceeded")
        if not segments:
            segments = [{"start_time": end, "end_time": next_end,
                         "executed": row.get("executed_controls", row.get("executed_control")),
                         "source": "unknown", "duration_estimated": True}]
        for segment in segments:
            _require(isinstance(segment, dict), "invalid execution segment")
            start, stop = segment.get("start_time"), segment.get("end_time")
            _require(_number(start) and _number(stop) and start >= interval_end - 1e-6 and stop >= start
                     and stop <= next_end + 1e-6, "overlapping/regressing execution segments")
            if start > interval_end + 1e-6:
                durations.append({**common, "state": "unknown", "reason": "unobserved_gap",
                                  "seconds": start - interval_end})
            owner, command_at = row, segment.get("command_at_s")
            if _number(command_at):
                matching = [(abs(command_at - when), candidate) for when, candidate in command_rows
                            if abs(command_at - when) <= 1e-5]
                if matching:
                    owner = min(matching, key=lambda pair: pair[0])[1]
            source = segment.get("source", "unknown")
            segment_reason = _reason(owner, source) if source != "unknown" else "unknown"
            drive = _controls(segment.get("executed", segment.get("executed_controls")))
            durations.append({**common, "state": _state(segment_reason, drive, owner), "reason": segment_reason,
                              "seconds": max(0., stop - max(start, interval_end))})
            interval_end = max(interval_end, stop)
        if next_end > interval_end + 1e-6:
            durations.append({**common, "state": "unknown", "reason": "unobserved_gap", "seconds": next_end - interval_end})
            interval_end = next_end
        end = next_end
    for window in episode.get("coaching_windows", []):
        _require(isinstance(window, dict), "invalid coaching window")
        instructions = window.get("instructions", [])
        actions = window.get("actions", [])
        _require(isinstance(instructions, list) and isinstance(actions, list), "invalid coaching ledger")
        for instruction in instructions:
            cue_id = instruction.get("instruction_id", instruction.get("event_id"))
            matching = [a for a in actions if cue_id in a.get("exposed_instruction_ids", [])]
            if not matching:
                cues.append({**common, "instruction_id": cue_id, "decision_id": window.get("decision_id"),
                             "status": "unmatched", "accepted": None, "executed_drive_mps": None})
            for action in matching:
                cues.append({**common, "instruction_id": cue_id, "decision_id": window.get("decision_id"),
                             "action_id": action.get("action_id"), "accepted": action.get("accepted"),
                             "status": "accepted" if action.get("accepted") is True else "discarded"
                             if action.get("accepted") is False else "unknown",
                             "executed_drive_mps": _controls(action.get("executed_controls"))})
    diagnostics = [a.get("diagnostics", {}) for a in episode.get("coaching_audits", {}).values() if isinstance(a, dict)]
    progress = [d["route_progress_m"] for d in diagnostics if _number(d.get("route_progress_m"))]
    summary = {**common, "intervals": len(rows), "nonstartup_intervals": sum(r["nonstartup"] for r in intervals),
               "runtime_fallback_intervals": sum(r["reason"] not in ("policy", "coach", "startup_neutral") for r in intervals),
               "accepted_policy_decisions": accepted, "completed_latency_samples": len(latency),
               "history_length_observed": sum(r["history_length"] is not None for r in intervals),
               "longest_timing_fallback_streak": longest, "duration_s": end,
               "fallback_rows": fallback_rows, "fallback_rows_with_actor_targets": fabricated,
               "fallback_rows_missing_task_reward": missing_rewards, "fallback_task_reward": fallback_reward,
               "route_progress_m": max(progress) if progress else episode.get("path_progress_m"),
               "success": episode.get("success"), "end_reason": episode.get("end_reason"),
               "task_return": episode.get("task_return", episode.get("raw_return"))}
    return summary, intervals, latency, durations, cues


def _aggregate(intervals, latency, fields):
    groups = {}
    for row in intervals:
        key = tuple(row.get(field) for field in fields)
        group = groups.setdefault(key, {**dict(zip(fields, key)), "intervals": 0, "nonstartup_intervals": 0,
            "runtime_fallback_intervals": 0, "accepted_policy_decisions": 0, "latency_samples": 0, "_latency": []})
        group["intervals"] += 1
        group["nonstartup_intervals"] += row["nonstartup"]
        group["runtime_fallback_intervals"] += row["reason"] not in ("policy", "coach", "startup_neutral")
        group["accepted_policy_decisions"] += row["policy_accepted"]
    for row in latency:
        key = tuple(row.get(field) for field in fields)
        if key in groups:
            groups[key]["_latency"].append(row["inference_seconds"])
    result = []
    for key, group in sorted(groups.items(), key=lambda pair: repr(pair[0])):
        samples = sorted(group.pop("_latency"))
        group["latency_samples"] = len(samples)
        group["latency_mean_s"] = sum(samples) / len(samples) if samples else None
        group["latency_max_s"] = max(samples) if samples else None
        group["fallback_fraction"] = (group["runtime_fallback_intervals"] / group["nonstartup_intervals"]
                                      if group["nonstartup_intervals"] else None)
        result.append(group)
    return result


def run(previous_root, store, check, *, source_root=None):
    """Audit original Fix11 media and optional Fix10 collection, writing only to store.

    ``check()`` is the campaign's cooperative budget/stop callback and may raise.
    Receipts seal source bytes as observed; a completed-unit manifest does not
    by itself seal historical episode sidecars, and this limitation is recorded.
    """
    roots = [Path(previous_root)] + ([Path(source_root)] if source_root is not None else [])
    _require(len(roots) <= MAX_ROOTS and len({p.resolve() for p in roots}) == len(roots), "duplicate source roots")
    target = Path(store.root).resolve()
    for root in roots:
        _require(_safe(root) and root.is_dir(), "missing/unsafe old root: " + str(root))
        _require(not target.is_relative_to(root.resolve()) and not root.resolve().is_relative_to(target),
                 "audit store must be separate from read-only sources")
    manifests, groups, skipped = [], [], []
    total, units = 0, 0

    def read(path, limit=MAX_SUMMARY_BYTES, nodes=MAX_NODES):
        nonlocal total
        check()
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "audit total scalar byte bound exceeded")
        return data, _json(data, path, nodes)

    for root in roots:
        directory = root / "units"
        _require(directory.is_dir(), "old root has no units: " + str(root))
        for unit in _children(directory):
            check()
            if not unit.is_dir() or not (unit / "coaching_media").exists():
                continue
            units += 1
            _require(units <= MAX_UNITS, "audit unit bound exceeded")
            if not (unit / "COMPLETED").exists():
                skipped.append({"path": str(unit), "reason": "unit incomplete"})
                continue
            _, marker = read(unit / "COMPLETED", 16 * 1024)
            manifest_data, manifest = read(unit / "manifest.json")
            _require(marker.get("manifest_sha256") == hashlib.sha256(manifest_data).hexdigest()
                     and manifest.get("status") == "completed", "old manifest checksum/status mismatch")
            _, config = read(unit / "config.json")
            if "config_hash" in manifest:
                canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
                _require(manifest["config_hash"] == hashlib.sha256(canonical.encode()).hexdigest(), "old config checksum mismatch")
            seal = {"path": str(unit / "manifest.json"), "sha256": marker["manifest_sha256"]}
            if source_root is not None and root == Path(source_root):
                if config.get("operation") != "collection":
                    continue
            elif config.get("operation") not in ("trajectory", "baseline"):
                continue
            candidates = [p for p in _children(unit / "coaching_media", MAX_MEDIA_ENTRIES)
                          if p.name.endswith(".episode.json") and p.is_file()]
            # Filename order is content-derived; spreading over it is deterministic
            # and avoids choosing only videos selected for their outcomes.
            selected = candidates if len(candidates) <= MAX_PER_UNIT else [
                candidates[i * len(candidates) // MAX_PER_UNIT] for i in range(MAX_PER_UNIT)]
            manifests.append({**seal, "unit": str(unit), "config": config.get("settings", {}),
                              "available_original_episodes": len(candidates), "selected_candidates": len(selected),
                              "included_episodes": 0, "included_bytes": 0, "truncated": len(selected) < len(candidates)})
            groups.append([(path, {"config": config, "unit": unit.name, "source_root": str(root.resolve()),
                                   "path": str(path.resolve()), "stratum": len(manifests) - 1}) for path in selected])
    quota = (MAX_TOTAL_BYTES - total) // max(1, len(groups))
    for manifest in manifests:
        manifest["byte_quota"] = quota
    included, episodes, intervals, latency, times, cues, seen = [], [], [], [], [], [], set()
    stopped = False
    for batch in zip_longest(*groups):
        for candidate in batch:
            if candidate is None:
                continue
            check()
            path, metadata = candidate
            stratum = manifests[metadata["stratum"]]
            if (len(included) >= MAX_EPISODES or total + path.stat().st_size > MAX_TOTAL_BYTES
                    or stratum["included_bytes"] + path.stat().st_size > quota):
                stopped = True
                stratum["truncated"] = True
                skipped.append({"path": str(path), "reason": "fair per-unit byte/episode quota"})
                continue
            if path.stat().st_size > MAX_SOURCE_BYTES:
                skipped.append({"path": str(path), "reason": "episode byte bound"})
                stratum["truncated"] = True
                continue
            data, payload = read(path, MAX_SOURCE_BYTES)
            summary, part, samples, duration, ledger = _reduce(payload, metadata)
            identity = (metadata["source_root"], metadata["unit"], summary["episode_id"])
            _require(identity not in seen, "duplicate original episode identity")
            seen.add(identity)
            if len(intervals) + len(part) > MAX_AUDIT_ROWS or len(cues) + len(ledger) > MAX_AUDIT_ROWS:
                stopped = True
                stratum["truncated"] = True
                skipped.append({"path": str(path), "reason": "audit row bound"})
                continue
            included.append({"episode_id": summary["episode_id"], "path": str(path.resolve()),
                             "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
            episodes.append(summary)
            stratum["included_episodes"] += 1
            stratum["included_bytes"] += len(data)
            intervals.extend(part)
            latency.extend(samples)
            times.extend(duration)
            cues.extend(ledger)
    by_time = defaultdict(float)
    for row in times:
        by_time[(row["phase"], row["condition"], row["environment"], row["state"], row["reason"]) ] += row["seconds"]
    time_rows = [{**dict(zip(("phase", "condition", "environment", "state", "reason"), key)), "seconds": seconds}
                 for key, seconds in sorted(by_time.items())]
    result = {"schema_version": 1, "version": VERSION, "source_roots": [str(r.resolve()) for r in roots],
        "selection_rule": "Original coaching_media episode JSON only; <=12 evenly spaced filenames per unit, unit-round-robin, equal per-unit byte quotas; no video/outcome filtering. Not balanced by outcome or elapsed history.",
        "bounded_selection": stopped or any(m["available_original_episodes"] > m["selected_candidates"] for m in manifests),
        "source_bytes_read": total, "manifests": manifests, "included_episodes": included,
        "included_episode_ids": [e["episode_id"] for e in episodes], "skipped": skipped,
        "denominators": {"episodes": len(episodes), "intervals": len(intervals),
            "nonstartup_intervals": sum(r["nonstartup"] for r in intervals),
            "completed_latency_samples": len(latency), "inference_jobs": None,
            "physical_seconds": sum(r["seconds"] for r in time_rows)},
        "by_condition_phase": _aggregate(intervals, latency, ("phase", "condition")),
        "elapsed_buckets": _aggregate(intervals, latency, ("phase", "condition", "environment", "elapsed_bucket_s")),
        "history_buckets": _aggregate(intervals, latency, ("phase", "condition", "history_length")),
        "episode_rows": episodes, "latency_rows": latency, "time_rows": time_rows, "cue_rows": cues,
        "fallback_evidence": {"rows_with_actor_targets": sum(e["fallback_rows_with_actor_targets"] for e in episodes),
            "rows_missing_task_reward": sum(e["fallback_rows_missing_task_reward"] for e in episodes),
            "decision_transition_reward_discount_verified": False},
        "limitations": ["Diagnostic saved-artifact selection is not an unbiased estimate for the whole campaign.",
            "Zero/pending inference timings are missing samples; completed samples are not a count of independent jobs.",
            "History lengths absent in original sidecars remain unknown; no window length is inferred from row index.",
            "Unmatched issued cues do not establish whether a discarded inference job saw them, or imply learned stopping.",
            "Actor-target absence and physical task rewards can be checked in saved rows; transition discount/reward retention needs separate producer tests, not checkpoint reconstruction.",
            "Source manifests seal summaries; episode sidecar digests record observed bytes, not a retroactive original seal.",
            "Moving means absolute executed drive >0.001 m/s, not measured chassis displacement; route progress uses saved diagnostics only."]}
    receipt = {"version": VERSION, "source_roots": result["source_roots"], "included_episodes": included,
               "manifests": manifests, "denominators": result["denominators"]}
    writer = getattr(store, "_write_root", None)
    if callable(writer):
        writer("audit-receipt.json", json.dumps(receipt, sort_keys=True, allow_nan=False).encode())
        result["receipt_path"] = "audit-receipt.json"
    check()
    store.checkpoint({"stage": "done", "audit": result})
    return result
