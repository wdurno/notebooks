"""Publish Plan 24's live notebook without importing or running the experiment.

Inputs (optional schema_version defaults to 1):
* status.json: run_id, phase, state, updated_at; optional operation, process_id,
  worker, block, method, next_job, done, total, elapsed_hours, cap_hours,
  forecast_hours, throughput (its label includes units), device, vram_gib,
  free_gib, vram (used_mib/total_mib), stage_limit_hours, latest_gate, message,
  takeaway and log (path relative to root or absolute).
* events.jsonl: one newline-committed object per event, with unique id, type,
  time and phase. Times may be ISO strings or Unix seconds. Other event types
  are counted without interpreting their payloads.
* foundation: source (teacher/student), split, successes and trials (keyed
  by near/far/left/right; omitted successes are zero), optional intervals,
  active_seconds and stage. One event per disjoint shard; do not reuse the
  same source/split/stage for a different evaluation panel.
* fit: update, train_loss and valid_loss (losses may be null).
* gate: message (the producer's verdict, not computed by the publisher).
* warning: message, optional code, severity, impact, action and
  needs_intervention (bool). warning_resolved: matching code.
"""

import base64
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote
from uuid import uuid4

import nbformat


_TAG = "plan24_live"
_CHOICES = ("near", "far", "left", "right")
_PHASES = ("Software", "Foundation", "Teaching", "Screen", "Lock", "Confirmation", "Decision")
_METHODS = "A: Incumbent; B: Corrections; C: Prior-data RL; D: Preference-conditioned; E: Simple settings."
_HANDOFF = Path(__file__).resolve().parents[1] / "picar" / "PLAN24_HANDOFF.md"
_NO_CHECK = object()


class _Conflict(Exception):
    pass


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(data, source, *, versioned=True):
    try:
        obj = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"{source}: {exc}") from exc
    _require(isinstance(obj, dict), f"{source}: expected a JSON object")
    if versioned:
        version = obj.get("schema_version", 1)
        _require(type(version) is int and version == 1, f"{source}: unsupported schema_version {version!r}")
    return obj


def _integer(value):
    return type(value) is int and value >= 0


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _time(value):
    if _number(value):
        return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec="seconds")
    _require(_text(value), "expected a timestamp string or Unix seconds")
    return value


def _phase(value):
    return f"{value}: {_PHASES[value]}" if _integer(value) and value < len(_PHASES) else value


def _read_status(path):
    status = _object(path.read_bytes(), path)
    for key in ("run_id", "phase", "state", "updated_at"):
        _require(key in status, f"{path}: missing {key}")
    _require(_text(status["run_id"]) and _text(status["state"]), f"{path}: invalid run_id or state")
    _require(_text(status["phase"]) or _integer(status["phase"]), f"{path}: invalid phase")
    _time(status["updated_at"])
    for key in ("done", "total"):
        _require(status.get(key) is None or _integer(status[key]), f"{path}: invalid {key}")
    if status.get("done") is not None and status.get("total") is not None:
        _require(status["done"] <= status["total"], f"{path}: done exceeds total")
    return status


def _foundation(panels, event):
    source, split, stage = event.get("source"), event.get("split"), event.get("stage")
    _require(source in ("teacher", "student") and _text(split) and (stage is None or _text(stage)),
             "invalid foundation source, split or stage")
    successes, trials = event.get("successes"), event.get("trials")
    _require(isinstance(successes, dict) and isinstance(trials, dict)
             and successes.keys() <= trials.keys() and trials.keys() <= set(_CHOICES),
             "invalid foundation convention keys in successes or trials")
    for choice, n in trials.items():
        k = successes.get(choice, 0)
        _require(_integer(n) and _integer(k) and k <= n, f"invalid foundation counts for {choice}")
    key = (source, split, stage)
    panel = panels.pop(key, None) or dict(successes=Counter(), trials=Counter())
    panel["successes"].update(successes)
    panel["trials"].update(trials)
    for field, check in (("intervals", _integer), ("active_seconds", _number)):
        value = event.get(field)
        if value is not None:
            _require(check(value) and value >= 0, f"invalid foundation {field}")
            panel[field] = panel.get(field, 0) + value
    panels[key] = panel


def _read_events(path):
    counts, panels, warnings, ids = Counter(), {}, {}, set()
    repair, timing, readiness, teaching = [], [], [], []
    fit, gate, partial = None, None, False
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return counts, panels, fit, gate, [], "No event journal yet.", repair, timing, readiness, teaching
    with stream:
        # Take a bounded snapshot while the coordinator can still append.
        remaining = os.fstat(stream.fileno()).st_size
        line = 0
        while remaining:
            raw = stream.readline(remaining)
            if not raw.endswith(b"\n"):
                partial = True
                break
            remaining -= len(raw)
            line += 1
            where = f"{path}:{line}"
            event = _object(raw, where)
            try:
                kind, ident, phase = event.get("type"), event.get("id"), event.get("phase")
                _require(_text(kind) and (_text(ident) or _integer(ident)), "invalid type or id")
                _require(ident not in ids, f"duplicate event id {ident!r}")
                _require(_text(phase) or _integer(phase), "invalid event phase")
                when = _time(event.get("time"))
                ids.add(ident)
                counts[kind] += 1
                if kind == "foundation":
                    _foundation(panels, event)
                elif kind == "fit":
                    _require(_integer(event.get("update")), "invalid fit update")
                    for key in ("train_loss", "valid_loss"):
                        _require(key in event and (event[key] is None or _number(event[key])), f"invalid fit {key}")
                    fit = event
                elif kind in ("repair_point", "timing_point"):
                    scores = event.get("counts")
                    _require((event.get("arm") in ("baseline", "ordinary", "targeted")
                              if kind == "repair_point" else event.get("profile") in ("nominal", "jitter"))
                             and _integer(event.get("budget")) and isinstance(scores, dict)
                             and set(scores) == set(_CHOICES), "invalid repair panel")
                    _require(all(isinstance(p, list) and len(p) == 2 and all(map(_integer, p))
                                 and p[0] <= p[1] for p in scores.values()), "invalid repair scores")
                    (repair if kind == "repair_point" else timing).append(event)
                elif kind == "readiness_point":
                    scores = event.get("counts")
                    _require(event.get("profile") in ("nominal", "jitter") and isinstance(scores, dict)
                             and set(scores) == {"stop", "passage"}, "invalid common-cue panel")
                    _require(all(isinstance(p, list) and len(p) == 2 and all(map(_integer, p))
                                 and p[0] <= p[1] for p in scores.values()), "invalid common-cue scores")
                    readiness.append(event)
                elif kind == "teaching_point":
                    teaching.append(event)
                elif kind == "gate" and _text(event.get("message")):
                    gate = event["message"]
                elif kind == "warning":
                    code = event.get("code", event.get("message"))
                    _require(_text(code) and _text(event.get("message")), "invalid warning code or message")
                    _require(type(event.get("needs_intervention", False)) is bool, "invalid needs_intervention")
                    previous = warnings.pop(code, {})
                    if previous.get("resolved"):
                        previous = {}
                    warnings[code] = dict(event, first=previous.get("first", when), last=when,
                                          count=previous.get("count", 0) + 1, resolved=False)
                elif kind == "warning_resolved":
                    code = event.get("code")
                    _require(_text(code), "invalid warning resolution code")
                    if code in warnings:
                        warning = warnings.pop(code)
                        warnings[code] = dict(warning, resolved=True)
            except (ValueError, OverflowError, OSError) as exc:
                raise ValueError(f"{where}: {exc}") from exc
    note = "A trailing event is not newline-committed and is not included." if partial else None
    return counts, panels, fit, gate, list(warnings.values()), note, repair, timing, readiness, teaching


def _md(value):
    if value is None:
        return "Not reported"
    if type(value) is float:
        return f"{value:.4g}"
    text = " ".join(str(value).split())
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\`*_\[\]|])", r"\\\1", text)


def _link(path, output):
    relative = os.path.relpath(path, output.parent)
    return quote(Path(relative).as_posix(), safe="/")


def _progress(root, output, status, counts, gate, note, conflict):
    s = status
    lines = ["# PiCar RL | Plan 24", "", f"**{_md(s['state'])}** | Phase {_md(_phase(s['phase']))}",
             "", f"**Run:** {_md(s['run_id'])}  ",
             f"**Heartbeat:** {_md(_time(s['updated_at']))}  ",
             f"**Published:** {datetime.now(timezone.utc).isoformat(timespec='seconds')}", ""]
    fields = (("Operation", "operation", ""), ("Worker", "worker", ""),
              ("Process", "process_id", ""), ("Block", "block", ""), ("Method", "method", ""),
              ("Next job", "next_job", ""), ("Active time", "elapsed_hours", " h"),
              ("Time cap", "cap_hours", " h"), ("Stage cap", "stage_limit_hours", " h"),
              ("Forecast", "forecast_hours", " h"),
              ("Throughput", "throughput", ""), ("Device", "device", ""),
              ("VRAM", "vram_gib", " GiB"), ("Free disk", "free_gib", " GiB"))
    lines += [f"**{label}:** {_md(s[key])}{unit}  " for label, key, unit in fields if s.get(key) is not None]
    vram = s.get("vram")
    if isinstance(vram, dict) and all(_integer(vram.get(k)) for k in ("used_mib", "total_mib")):
        lines.append(f"**VRAM:** {vram['used_mib']}/{vram['total_mib']} MiB  ")
    if s.get("done") is not None and s.get("total") is not None:
        lines.append(f"**Queue:** {s['done']}/{s['total']} done; {s['total'] - s['done']} remaining  ")
    for label, value in (("Latest gate", s.get("latest_gate") or gate),
                         ("Takeaway", s.get("takeaway") or s.get("message"))):
        if value is not None:
            lines += ["", f"**{label}:** {_md(value)}"]
    lines += ["", f"**Condition key:** {_METHODS}", "", f"**Committed events:** {counts.total()}"]
    if counts:
        top = counts.most_common(8)
        lines[-1] += " (" + ", ".join(f"{_md(kind)}: {n}" for kind, n in top)
        lines[-1] += f", other: {counts.total() - sum(n for _, n in top)})" if len(counts) > len(top) else ")"
    if note:
        lines += ["", note]
    if conflict:
        lines += ["", "**Publication conflict:** the original notebook was left untouched."]
    links = [f"[Status]({_link(root / 'status.json', output)})",
             f"[Event history]({_link(root / 'events.jsonl', output)})"]
    if _text(s.get("log")):
        links.append(f"[Operation log]({_link(root / s['log'], output)})")
    links.append(f"[Recovery and resume]({_link(_HANDOFF, output)}#detached-launch-and-resume)")
    return "\n".join(lines + ["", " | ".join(links)])


def _warnings(warnings):
    lines = ["## Recent Warnings", ""]
    if not warnings:
        return "\n".join(lines + ["No warnings recorded."])
    recent = sorted(reversed(warnings), key=lambda w: (w["resolved"], not w.get("needs_intervention")))
    lines += [f"{sum(not w['resolved'] for w in warnings)} open; showing up to 5, open first.", "",
              "| Severity / warning | First / last | Count | Impact / action | Intervention |",
              "| --- | --- | ---: | --- | --- |"]
    for w in recent[:5]:
        intervention = "Resolved" if w["resolved"] else "Needed" if w.get("needs_intervention") else "Not requested"
        lines.append(f"| {_md(w.get('severity', 'warning'))}: {_md(w['message'])} | "
                     f"{_md(w['first'])} / {_md(w['last'])} | {w['count']} | "
                     f"{_md(w.get('impact'))} / {_md(w.get('action'))} | {intervention} |")
    return "\n".join(lines)


@lru_cache(maxsize=8)
def _plot(series):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.4, 3), layout="constrained")
    ax = fig.subplots()
    width = 0.8 / len(series)
    for i, (label, pairs) in enumerate(series):
        positions = [x + width * (i - (len(series) - 1) / 2) for x, (_, n) in enumerate(pairs) if n]
        values = [100 * k / n for k, n in pairs if n]
        ax.bar(positions, values, width=width, label=label)
    ax.set(xticks=range(len(_CHOICES)), xticklabels=[c.title() for c in _CHOICES],
           xlim=(-0.5, len(_CHOICES) - 0.5), ylim=(0, 105), ylabel="Clean success (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=min(2, len(series)), frameon=False)
    with BytesIO() as stream:
        FigureCanvasAgg(fig).print_png(stream)
        return base64.b64encode(stream.getvalue()).decode("ascii")


def _results(panels, fit):
    lines = ["## Foundation", "", "Instructed driving by split. Provisional; not a qualification decision.",
             "The teacher is a feasibility control, not an eligible policy.", ""]
    attachments = {}
    if panels:
        # Keep the latest panels, without pooling layouts across evidence roles.
        recent = list(panels.items())[-4:]
        series = tuple((f"{source.title()} {i}", tuple((p["successes"][c], p["trials"][c]) for c in _CHOICES))
                       for i, ((source, _, _), p) in enumerate(recent, 1))
        if any(n for _, pairs in series for _, n in pairs):
            attachments["foundation.png"] = {"image/png": _plot(series)}
            lines += ["![Clean success by convention](attachment:foundation.png)", ""]
        if len(panels) > len(recent):
            lines += [f"Showing the {len(recent)} latest panels; earlier evidence is in the event history.", ""]
        lines += ["| Panel | Split / stage | Near | Far | Left | Right | Intervals | Active seconds |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for (label, pairs), ((_, split, stage), p) in zip(series, recent):
            scores = " | ".join(f"{k}/{n}" if n else "Not measured" for k, n in pairs)
            lines.append(f"| {label} | {_md(split)} / {_md(stage)} | {scores} | "
                         f"{_md(p.get('intervals'))} | {_md(p.get('active_seconds'))} |")
    else:
        lines.append("No instructed evaluations recorded.")
    if fit:
        lines += ["", f"**Latest fit:** update {fit['update']}; train loss {_md(fit['train_loss'])}; "
                  f"validation loss {_md(fit['valid_loss'])}."]
    return "\n".join(lines), attachments


@lru_cache(maxsize=8)
def _repair_plot(points, xlabel="Additional unique teacher-labeled control intervals"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.5, 5), layout="constrained")
    for i, (choice, ax) in enumerate(zip(_CHOICES, fig.subplots(2, 2, sharex=True, sharey=True).flat)):
        for arm, color in (("ordinary", "#376a9c"), ("targeted", "#be5a41")):
            rows = sorted((n, 100 * s[i][0] / s[i][1]) for a, n, s in points
                          if a in (arm, "baseline") and s[i][1])
            if rows:
                ax.plot(*zip(*rows), "o-", label=arm.title(), color=color)
        ax.axhline(80, ls="--", lw=1, color="#515151", label="80% per-maneuver target")
        ax.set(title=choice.title(), ylim=(0, 105))
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel(xlabel)
    fig.supylabel("Clean success (%)")
    with BytesIO() as stream:
        FigureCanvasAgg(fig).print_png(stream)
        return base64.b64encode(stream.getvalue()).decode("ascii")


def _repair_curves(rows, root, output):
    lines = ["## Phase 1C: Driving With More Demonstrations", "",
             "Same development starts at each budget. Zero is the existing student, "
             "not a policy trained without demonstrations. Qualification is separate: "
             "90% equally weighted overall and at least 80% per maneuver.", ""]
    points = tuple((r["arm"], r["budget"], tuple(tuple(r["counts"][c]) for c in _CHOICES))
                   for r in rows if not r["panel"].startswith(("qualification", "long-")))
    attachments = {}
    if points:
        attachments["repair.png"] = {"image/png": _repair_plot(points)}
        lines += ["![Clean success by new-label budget](attachment:repair.png)", ""]
    lines += ["| Panel | New labels | Near | Far | Left | Right |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows[-8:]:
        scores = " | ".join(f"{k}/{n}" for k, n in (row["counts"][c] for c in _CHOICES))
        lines.append(f"| {_md(row['panel'])} | {row['budget']:,} | {scores} |")
    for row in rows:
        links = []
        for clip in row.get("clips", ()):
            path = (root / clip["path"]).resolve()
            if path.is_relative_to(root.resolve()) and path.is_file():
                links.append(f"[{_md(clip['label'])}]({_link(path, output)})")
        if links:
            lines += ["", f"**{_md(row['panel'])} preselected replays:** " + " | ".join(links)]
    return "\n".join(lines), attachments


def _long_curves(rows):
    lines = ["## Phase 1C Follow-Up: Longer Fits", "",
             "Both arms reuse exactly 16,000 additional labels plus the same original-data mix. "
             "The original 1,200-update fits are the reference. "
             "These are matched development starts, not qualification results.", ""]
    points = []
    columns = ["| Method | Updates | Near | Far | Left | Right | Overall |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        label = row["panel"]
        if label.startswith("long-"):
            update = int(label.rsplit("-", 1)[1])
        elif label in ("ordinary-16000", "targeted-16000"):
            update = 1200
        else:
            continue
        totals = tuple(tuple(row["counts"][c]) for c in _CHOICES)
        points.append((row["arm"], update, totals))
        rates = [f"{k}/{n}" for k, n in totals]
        columns.append(f"| {row['arm'].title()} | {update:,} | " + " | ".join(rates)
                       + f" | {sum(k for k, _ in totals)}/{sum(n for _, n in totals)} |")
    if points:
        chart = _repair_plot(tuple(points), "Optimizer updates (same demonstrations)")
        return "\n".join(lines + ["![Closed-loop success by optimizer updates](attachment:long-fit.png)", ""]
                         + columns), {"long-fit.png": {"image/png": chart}}
    return "\n".join(lines + ["No checkpoint results published yet."]), {}


def _timing_results(rows):
    lines = ["## Phase 1C: Timing-Aware Driving", "",
             "One-second policy decisions, bounded command refresh, and latched expiry. "
             "Jitter is a simulator assumption, not measured physical timing. "
             "No layout, success threshold, or safety rule was relaxed.", ""]
    if not rows:
        return "\n".join(lines + ["Awaiting the first closed-loop timing scores."]), {}
    recent = rows[-8:]
    series = tuple((f"{row['name']} / {row['profile']}",
                    tuple(tuple(row["counts"][c]) for c in _CHOICES)) for row in rows[-4:])
    lines += ["![Matched timing-panel success](attachment:timing.png)", "",
              "| Panel | Timing | Near | Far | Left | Right | Overall | Lease misses |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in recent:
        counts = [row["counts"][c] for c in _CHOICES]
        rates = " | ".join(f"{k}/{n}" for k, n in counts)
        lines.append(f"| {_md(row['name'])} | {_md(row['profile'])} | {rates} | "
                     f"{sum(k for k, _ in counts)}/{sum(n for _, n in counts)} | {row['missed']} |")
    lines += ["", "Selection panels are development-only; only the explicitly labelled fresh panels qualify a fit."]
    return "\n".join(lines), {"timing.png": {"image/png": _plot(series)}}


def _readiness_results(rows):
    lines = ["## Foundation Readiness: Common Cue", "",
             "The policy sees the same generic cue in every trial and receives no owner setting. "
             "These scores describe clean completion, not preference adherence.", "",
             "| Learner | Timing | Stop | Passage | Lease misses | Task routing errors |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        counts = " | ".join(f"{k}/{n}" for k, n in (row["counts"][task] for task in ("stop", "passage")))
        lines.append(f"| {_md(row['label'])} | {_md(row['profile'])} | {counts} | "
                     f"{row['expiry']} | {row['wrong_task']} |")
    return "\n".join(lines), {}


def _incumbent_confirmation(critic, ready):
    lines = ["## Phase 1D: Fresh Incumbent Confirmation", "",
             f"The held-out panel contains {critic['complete']}/{critic['episodes']} complete episodes "
             f"and {critic['transitions']:,} transitions. "
             f"{critic['tails']} terminal intervals were credited to the preceding command.", "",
             "| Readiness check | Result |", "| --- | --- |",
             f"| Held-out return MSE | {critic['before_mse']:.6g} before, {critic['after_mse']:.6g} after "
             f"({'passed' if critic['passed'] else 'not met'}) |"]
    if ready is not None:
        archive = ready["numerics"]
        lines += [f"| Initial Fisher trace | {archive['fisher_trace']:.5g} |",
                  f"| EWC penalty on a displacement probe | {archive['probe_penalty']:.5g} |",
                  "| Restored policy | Common-cue gate passed at both timings (see table above) |"]
    lines += ["", "The critic was initialized for the frozen policy's executed action. This does not "
              "qualify unexplored residual actions. No Phase 2 teaching was run in this confirmation."]
    return "\n".join(lines), {}


def _teaching_results(summary):
    lines = ["## Phase 2: Can Local Corrections Teach A Preference?", "",
             "Development pilot only. The frozen driving policy learns small settings from executed "
             "teacher takeovers. Docking uses a separate visible context; this does not test whether "
             "arbitrary shared neural parameters resist forgetting.", "",
             "| Condition | Held-out successes |", "| --- | ---: |"]
    for key, label in (("no_teaching", "Ball: no teaching"), ("personalized", "Ball: after teaching"),
                       ("retained", "Ball: after docking interference"), ("dock_before", "Dock: before teaching"),
                       ("dock_after", "Dock: after teaching"), ("dock_no_update", "Dock: no-update control")):
        k, n = summary[key]
        lines.append(f"| {label} | {k}/{n} ({100 * k / max(n, 1):.1f}%) |")
    lines += ["", f"**Development gate:** {'passed' if summary['success_gate'] else 'not met'}. "
              "No Phase 3 comparison was run."]
    return "\n".join(lines), {}


def _phase3_results(profile, final, incumbent=None, *, previous_profile=False, a_repair=None):
    lines = ["## Phase 3: Established Methods", "",
             "Development screen only. A is the incumbent; B learns from corrections; C uses prior-data RL; "
             "D learns an objective vector with a frozen policy; E learns physical settings.", ""]
    if a_repair is not None and a_repair["passed"]:
        selected = a_repair["selected_variant"]
        chosen = next(row for row in a_repair["rows"] if row["variant"] == selected)
        lines += [f"**Repaired A TD backup:** {_a_backup(chosen['backup'])}; "
                  f"update cadence: every {chosen['cadence']} intervals. Calibration passed.", ""]
    if profile is not None:
        split = "training_runtime" in next(iter(profile["methods"].values()))["cost"]
        label = "Previous profile: prior E+BCD acceptance only" if previous_profile else "Profile"
        lines.extend([f"**{label}:** {profile['message']} "
                      f"Projected total: {profile['forecast_hours']:.1f} active hours.", "",
                      "| Arm | Training service p99 (s) | Missed / training intervals |" if split else
                      "| Arm | Service p99 (s) | Missed / measured intervals |",
                      "| --- | ---: | ---: |"])
        for arm, result in sorted(profile["methods"].items()):
            if previous_profile and arm == "A":
                continue
            cost = result["cost"].get("training_runtime", result["cost"])
            lines.append(f"| {arm} | {cost['p99_s']:.3f} | "
                         f"{max(cost['late'], cost['expiry'])}/{cost['ticks']:,} |")
        lines.append("")
        if previous_profile:
            lines += ["These previous receipts do not qualify repaired A. The current profile is still gated.", ""]
        if profile.get("matched_e"):
            reuse = "A–D are reused from the same matched profile; E was rerun."
            if previous_profile:
                reuse = "B-D and E below belong to the previous matched profile."
            elif a_repair is not None:
                reuse = "Repaired A uses current calibration; B-E retain their previous acceptance receipts."
            lines += [reuse, "",
                      "| E check | Retained ball success | Docking success | Result |",
                      "| --- | ---: | ---: | --- |"]
            for name, key in (("Matched", "matched_e"), ("Opposing preferences", "opposed_e")):
                check = profile[key]
                if check is not None:
                    lines.append(f"| {name} | {check['ball_retained']:.1%} | {check['dock_final']:.1%} | "
                                 f"{'passed' if check['passed'] else 'not met'} |")
            lines.append("")
    else:
        lines.extend(["Acceptance and profiling are in progress. The six-block screen is still gated.", ""])
    if incumbent is not None:
        lines += ["**Incumbent tuning:** " + ("At least one cadence improved retained success." if incumbent["passed"]
                                              else "No cadence met both retained lift and timing. Screen held."), "",
                  "| A cadence | Unpersonalized | After interference | Timing |", "| --- | ---: | ---: | --- |"]
        for row in incumbent["rows"]:
            lines.append(f"| Every {4 if row['variant'] else 1} interval(s) | {row['initial']:.1%} | "
                         f"{row['retained']:.1%} | {'passed' if row['operational'] else 'not met'} |")
        lines.append("")
    if final is not None:
        lines.extend([f"**Completed paired blocks:** {final['valid_blocks']}. "
                      f"**Development nominee:** {final['nominee'] or 'none'}.", "",
                      "| Arm | Retained success | Final docking | Eligible |",
                      "| --- | ---: | ---: | --- |"])
        for arm, row in sorted(final["arms"].items()):
            lines.append(f"| {arm} | {row['ball']:.1%} | {row['dock']:.1%} | "
                         f"{'yes' if row['eligible'] else 'no'} |")
        lines.extend(["", "These are development results. Phase 4 was not dispatched."])
    return "\n".join(lines), {}


def _a_backup(value):
    return {"sampled": "Unchanged sampled TD backup",
            "actor_mean": "Actor-mean target-only backup"}.get(value, "Not reported")


def _a_repair_row(result, variant):
    values, cost = result["outcomes"]["short"], result["cost"]
    stats, audit = values.get("stats", {}), result.get("audit", {})
    measurements = (cost["training_runtime"], cost["evaluation_runtime"]) if "training_runtime" in cost else (cost,)
    operational = all(not m["invalid"] and m["p99_s"] < 1.
                      and max(m["late"], m["expiry"]) <= .01 * m["ticks"] for m in measurements)
    return dict(variant=variant, backup="actor_mean" if variant else "sampled", cadence=4,
                initial=values["initial_ball"], acquisition=values["ball_before"], retained=values["ball"],
                dock=values["dock"], generic_initial=audit.get("generic_initial"), generic_after=values["old"],
                operational=operational, provenance_ok=audit.get("provenance_ok"),
                fd_hits=stats.get("fd_fits"), ewc_hits=stats.get("ewc_fits"), seconds=cost.get("wall_s"))


def _phase3_a_repair(status, verdict, histories):
    lines = ["## Phase 3A: Repair A's Residual Provenance And TD Backup", "",
             "Earlier A tuning held without retained owner-specific lift, and generic driving collapsed. "
             "This bounded A-only calibration repairs the action-label defect and isolates the TD backup.", "",
             "| Condition | Residual provenance | TD backup | Update cadence |",
             "| --- | --- | --- | --- |",
             "| A0 | Exact sampled residual matched to execution | Unchanged sampled TD backup | Every 4 intervals |",
             "| A1 | Exact sampled residual matched to execution | Actor-mean target-only backup | Every 4 intervals |",
             "", "Takeovers use the explicitly constructed supervisor residual, not the rejected policy sample. "
             "The actor-mean backup follows the learned mean, not a fixed zero residual. "
             "Likelihood variances, FD and EWC are unchanged in both conditions.", ""]
    rows = verdict["rows"] if verdict is not None else histories
    if verdict is None:
        lines += [f"**A-repair verdict:** pending. **Completed calibration histories:** {len(rows)}/2. "
                  f"State: {_md(status.get('state'))}. The six-block screen remains gated.", ""]
    elif verdict["passed"]:
        selected = next(row for row in rows if row["variant"] == verdict["selected_variant"])
        lines += [f"**A-repair verdict:** passed. **Chosen TD backup:** {_a_backup(selected['backup'])}.", "",
                  _md(verdict["message"]), "",
                  "Automatic Phase 3 continuation requires the current profile and all remaining KPI gates to pass.", ""]
    else:
        lines += ["**A-repair verdict:** held (not passed). The six-block screen remains held.", "",
                  _md(verdict["message"]), ""]
    if rows:
        def rate(value):
            return f"{value:.1%}" if _number(value) else "Not reported"

        def check(value):
            return "passed" if value is True else "not met" if value is False else "Not reported"

        lines += ["| TD backup | Ball initial / acquisition / retained | Dock | Generic initial / after | "
                  "Timing / provenance | FD / EWC hits | Wall time (s) |",
                  "| --- | ---: | ---: | ---: | --- | ---: | ---: |"]
        for row in sorted(rows, key=lambda row: row["variant"]):
            ball = " / ".join(rate(row.get(key)) for key in ("initial", "acquisition", "retained"))
            generic = " / ".join(rate(row.get(key)) for key in ("generic_initial", "generic_after"))
            lines.append(f"| {_a_backup(row['backup'])} | {ball} | {rate(row.get('dock'))} | {generic} | "
                         f"{check(row.get('operational'))} / {check(row.get('provenance_ok'))} | "
                         f"{_md(row.get('fd_hits'))} / {_md(row.get('ewc_hits'))} | {_md(row.get('seconds'))} |")
    return "\n".join(lines), {}


def _phase3_a_timing(status, result):
    lines = ["## Phase 3A: Issue The Command Before Fitting", "",
             "Incumbent only. The fit runs after command acceptance, against the same action, refresh, "
             "and observation-age rules. Any work past the next capture is charged to the next delivery."]
    if result is None:
        lines += ["", f"**Timing diagnostic:** {_md(status.get('state'))}. The full screen is still held."]
    else:
        lines += ["", "| Measure | Result |", "| --- | ---: |",
                  f"| Late intervals | {result['late']}/{result['ticks']:,} |",
                  f"| Lease expiries | {result['expiry']} |",
                  f"| Service p99 | {result['p99_service_s']:.3f} s |",
                  f"| Fit p99 | {result['p99_fit_s']:.3f} s |" if result["p99_fit_s"] is not None
                  else "| Fit p99 | Not measured |",
                  f"| Fits spilling past a capture | {result['spills']}/{result['fits_after_issue']} |",
                  f"| Learner updates accounted for | {'yes' if result['fit_accounting_ok'] else 'no'} |",
                  "", f"**Timing diagnostic:** {'passed' if result['passed'] else 'not met'}. "
                  "This did not dispatch the full Phase 3 profile or screen."]
    return "\n".join(lines), {}


def _phase3_e_docking(status, calibration, verdict):
    lines = ["## Phase 3A: Repair The Simple Docking Setting", "",
             "Only E's docking estimator changes. It uses one camera measurement from a sustained, "
             "executed stop, with the existing 120-second attention cap."]
    if calibration is not None:
        fitted = calibration["fitted"]
        cue = {"red_span": "broad red mask (color-audit attempt)", "dock_marker": "visible bay markers",
               "dock_ball_span": "ball width", "dock_marker_presence": "visible bay markers"}.get(
            fitted["channel"] if fitted else None, "neither qualified")
        lines += ["", f"**Camera cue selected on calibration layouts:** {cue}."]
    if verdict is None:
        lines += ["", f"**E-only diagnostic:** {_md(status.get('state'))}."]
    else:
        lines += ["", "| Corrected bay | Before | After | Attention | Gate |", "| --- | ---: | ---: | ---: | --- |"]
        for row in verdict["trials"]:
            prior, after = row["before"], row["after"]
            lines.append(f"| {row['choice']} | {prior['correct']}/{prior['n']} | {after['correct']}/{after['n']} | "
                         f"{row['attention_s']} s | {'passed' if row['passed'] else 'not met'} |")
        lines += ["", "The learner started each check with the opposite bay setting. This is an E-only "
                         "diagnostic. It did not dispatch the Phase 3 screen."]
    return "\n".join(lines), {}


def _validate(book):
    _require(book.get("nbformat") == 4 and _integer(book.get("nbformat_minor"))
             and isinstance(book.get("cells"), list), "expected a v4 notebook")
    # Precheck IDs because nbformat can otherwise repair malformed notebooks in place.
    if book.get("nbformat_minor", 0) >= 5:
        ids = [cell.get("id") for cell in book["cells"] if isinstance(cell, dict)]
        _require(len(ids) == len(book["cells"]) and all(_text(i) for i in ids)
                 and len(set(ids)) == len(ids), "missing or duplicate notebook cell IDs")
    nbformat.validate(book)


def _read_notebook(output):
    _require(not output.is_symlink(), "cannot publish to a notebook symlink")
    try:
        raw = output.read_bytes()
    except FileNotFoundError:
        return None, dict(nbformat.v4.new_notebook())
    book = _object(raw, output, versioned=False)
    _validate(book)
    return raw, book


def _digest(cell):
    data = dict(cell, metadata={k: v for k, v in cell["metadata"].items() if k != _TAG})
    if isinstance(data["source"], list):
        data["source"] = "".join(data["source"])
    return sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def _refresh(book, sections, *, conflict=False):
    cells = book["cells"]
    used = {cell.get("id") for cell in cells}
    pending = dict(sections)
    configured = set(pending)
    refreshed = []

    def make(name, content, ident=None):
        source, attachments = content
        cell = dict(cell_type="markdown", source=source, metadata={})
        if attachments:
            cell["attachments"] = attachments
        if book["nbformat_minor"] >= 5:
            if ident is None:
                ident = f"plan24-{name}"
                while ident in used:
                    ident += "-new"
            used.add(ident)
            cell["id"] = ident
        cell["metadata"][_TAG] = {"section": name, "digest": _digest(cell)}
        return cell

    for cell in cells:
        if _TAG not in cell["metadata"]:
            refreshed.append(cell)
            continue
        if conflict:
            continue
        tag = cell["metadata"][_TAG]
        name = tag.get("section") if isinstance(tag, dict) else None
        if not isinstance(name, str) or tag.get("digest") != _digest(cell):
            raise _Conflict("a managed cell was edited")
        if name not in pending:
            if name in configured:
                raise _Conflict("a managed section appears twice")
            refreshed.append(cell)
            continue
        refreshed.append(make(name, pending.pop(name), cell.get("id")))
    refreshed.extend(make(name, content) for name, content in pending.items())
    return dict(book, cells=refreshed)


def _atomic(output, data, expected=_NO_CHECK):
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".plan24-", suffix=".tmp", dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if expected is not _NO_CHECK:
            try:
                current = output.read_bytes() if not output.is_symlink() else _NO_CHECK
            except FileNotFoundError:
                current = None
            if current != expected:
                raise _Conflict("the notebook changed during publication")
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)


def _write_notebook(output, book, expected):
    _validate(book)
    _atomic(output, (json.dumps(book, ensure_ascii=True, indent=1, allow_nan=False) + "\n").encode(), expected)


def publish(root: str | Path, output: str | Path) -> Path:
    """Return the published Path (a named sibling on conflict). Safe to retry."""
    from . import storage

    root, output = Path(root), Path(output)
    _require(output.suffix == ".ipynb" and not output.is_symlink(), "expected a regular .ipynb output")
    _require(not any((parent / "COMPLETED").exists() for parent in output.resolve().parents),
             "cannot publish inside completed artifacts")
    status = {}
    try:
        status = _read_status(root / "status.json")
        counts, panels, fit, gate, warnings, note, repair, timing, readiness, teaching = _read_events(
            root / "events.jsonl")
        contract = root / "repair-contract.json"
        confirmation = root / "confirmation-contract.json"
        critic = ready = screening = final = timing_a = dock_cal = dock_result = incumbent = None
        a_verdict, a_histories, previous_profile = None, [], False
        if confirmation.exists():
            source = _object(confirmation.read_bytes(), confirmation, versioned=False)["source"]
            contract = Path(source) / "repair-contract.json"
            critic = storage.sealed(root, "fresh-critic-gate", verify=True)
            ready = storage.sealed(root, "incumbent-ready", verify=True)
        repair_contract = {}
        if contract.exists():
            repair_contract = _object(contract.read_bytes(), contract, versioned=False)
            parent = Path(repair_contract["parent"])
            _, panels, fit, _, _, _, _, _, _, _ = _read_events(parent / "events.jsonl")
            if "incumbent_confirmation" in repair_contract:
                qualified = Path(repair_contract["incumbent_confirmation"])
                critic = storage.sealed(qualified, "fresh-critic-gate", verify=True)
                ready = storage.sealed(qualified, "incumbent-ready", verify=True)
            if repair_contract.get("a_repair"):
                a_verdict = storage.sealed(root, "a-repair-verdict", verify=True)
                if a_verdict is None:
                    for variant in (0, 1):
                        history = storage.sealed(root, f"p3-tune-00-A-v{variant}-result", verify=True)
                        if history is not None:
                            a_histories.append(_a_repair_row(history, variant))
            if "teaching_root" in repair_contract:
                if repair_contract.get("a_repair"):
                    if a_verdict is not None and a_verdict["passed"]:
                        screening = storage.sealed(root, "phase3-profile-gate", verify=True)
                    if screening is None:
                        profile_root = Path(repair_contract["phase3_profile_root"])
                        screening = storage.sealed(profile_root, "phase3-profile-gate", verify=True)
                        previous_profile = screening is not None
                else:
                    profile_root = Path(repair_contract.get("phase3_baseline", root))
                    screening = storage.sealed(profile_root, "phase3-profile-gate", verify=True)
                    incumbent = storage.sealed(root, "phase3-a-informativeness", verify=True)
                final = storage.sealed(root, "phase3-screen", verify=True)
            if "phase3_baseline" in repair_contract:
                timing_a = storage.sealed(root, "a-after-issue-verdict", verify=True)
            if "a_after_issue_root" in repair_contract:
                timing_a = storage.sealed(Path(repair_contract["a_after_issue_root"]),
                                          "a-after-issue-verdict", verify=True)
            if repair_contract.get("dock_repair") or "dock_repair_root" in repair_contract:
                dock_root = Path(repair_contract.get("dock_repair_root", root))
                dock_cal = storage.sealed(dock_root, "e-dock-sensor-calibration", verify=True)
                dock_result = storage.sealed(dock_root, "e-dock-repair-verdict", verify=True)
        raw, book = _read_notebook(output)
        results = _results(panels, fit)

        def sections(conflict):
            main = (("status", (_progress(root, output, status, counts, gate, note, conflict), {})),
                    ("warnings", (_warnings(warnings), {})), ("foundation", results))
            if repair:
                main += (("repair", _repair_curves(
                    [row for row in repair if not row["panel"].startswith("long-")], root, output)),)
            if "data_run" in repair_contract:
                main += (("long-fit", _long_curves(repair)),)
            if "warm_start" in repair_contract:
                main += (("timing", _timing_results(timing)),)
            if readiness:
                main += (("readiness", _readiness_results(readiness)),)
            if critic is not None:
                main += (("incumbent-confirmation", _incumbent_confirmation(critic, ready)),)
            if teaching:
                main += (("teaching", _teaching_results(teaching[-1])),)
            if "teaching_root" in repair_contract:
                main += (("phase3", _phase3_results(screening, final, incumbent,
                                                   previous_profile=previous_profile, a_repair=a_verdict)),)
            if repair_contract.get("a_repair"):
                main += (("phase3-a-repair", _phase3_a_repair(status, a_verdict, a_histories)),)
            if "phase3_baseline" in repair_contract or "a_after_issue_root" in repair_contract:
                main += (("phase3-a-timing", _phase3_a_timing(status, timing_a)),)
            if repair_contract.get("dock_repair") or "dock_repair_root" in repair_contract:
                main += (("phase3-e-docking", _phase3_e_docking(status, dock_cal, dock_result)),)
            return main

        try:
            _write_notebook(output, _refresh(book, sections(False)), raw)
        except _Conflict:
            try:
                _, book = _read_notebook(output)
            except (OSError, ValueError, nbformat.ValidationError):
                pass  # Use the last valid snapshot if an editor is still saving.
            stem = output.stem.split(".plan24-conflict-", 1)[0]
            sibling = output.with_name(f"{stem}.plan24-conflict-{uuid4().hex[:12]}.ipynb")
            _write_notebook(sibling, _refresh(book, sections(True), conflict=True), None)
            logging.getLogger(__name__).warning("Notebook conflict; published Plan 24 report to %s", sibling)
            return sibling
        return output
    except Exception as exc:
        fallback = f"Plan 24 publication failed: {type(exc).__name__}: {exc}\n"
        if status:
            fallback += f"Run {status['run_id']}; phase {status['phase']}; state {status['state']}.\n"
            fallback += f"Heartbeat: {_time(status['updated_at'])}\n"
            if _text(status.get("message")):
                fallback += f"Status: {status['message']}\n"
        try:
            _atomic(output.with_suffix(".status.txt"), fallback.encode("utf-8"))
        except OSError:
            pass  # Preserve the original failure if the filesystem is unavailable.
        raise
