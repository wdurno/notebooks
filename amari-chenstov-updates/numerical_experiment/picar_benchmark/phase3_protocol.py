"""Paired Plan 24 screening histories on versioned, resumable simulator units."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch

from . import storage, teacher, teaching, timing_campaign
from .phase3_sim import rollout
from .phase3_types import pack, project, unpack


METHODS = ("A", "B", "C", "D", "E")
SHORT, FULL, DOCK = 2100, 3000, 600
CHUNK = 240
OWNERS = tuple((a, b, c) for c in ("near", "far") for a in ("near", "far") for b in ("left", "right"))


class Fixed:
    """Owner-neutral default, or explicitly instructed prior-only controller."""

    def __init__(self, option=0, seed=None):
        self.option, self.rng = option, np.random.default_rng(seed)

    def act(self, frame, *, explore):
        out = frame.controls[self.option]
        if explore:
            out = project(out + torch.tensor(self.rng.normal(0, .035, 2), dtype=out.dtype))
        return out

    def observe(self, item):
        pass


def owner_for(c, bank, index):
    # Pair and counterbalance each of the three preference marginals, even
    # with six blocks; the challenge assignment remains separate from tasks.
    if bank == "screen":
        p = np.random.default_rng(c.seed("p3:screen:owner-order")).permutation((0, 1, 2, 5, 6, 7))
        selected = int(p[index])
    else:
        selected = c.seed(f"p3:{bank}:owner:{index}") % len(OWNERS)
    return dict(zip(teaching.OPTIONS, OWNERS[selected], strict=True))


def panel(c, tag, *, mini=False):
    seen = set()

    def acquire(name, size, *, qualification):
        rows = timing_campaign.bank(c, f"p3-{tag}-{name}", size, qualification=qualification)
        seeds = {s.seed for s in rows}
        if len(seeds) != len(rows) or seen & seeds:
            raise RuntimeError("Phase 3 layout split contains overlapping seeds")
        seen.update(seeds)
        return {task: tuple(s for s in rows if s.task == task) for task in ("stop", "passage")}

    train = acquire("train", 2 if mini else 12, qualification=False)
    test = acquire("test", 1 if mini else 12, qualification=True)
    train["dock"] = acquire("dock-train", 2 if mini else 6, qualification=False)["stop"]
    test["dock"] = acquire("dock-test", 1 if mini else 6, qualification=True)["stop"]
    audit_banks(c)
    return train, test


def audit_banks(c):
    owners = {}
    for path in (c.root / "units").glob("bank-p3-*"):
        document = storage.sealed(c.root, path.name)
        if "accepted" not in document or not isinstance(document["accepted"], list):
            continue  # Per-layout subunit, not a sealed bank manifest.
        for scene in document["accepted"]:
            prior = owners.setdefault(scene["seed"], path.name)
            if prior != path.name:
                raise RuntimeError(f"A Phase 3 layout was reused across {prior} and {path.name}")


def prior(c, model, *, count=32):
    bank = timing_campaign.bank(c, "p3-owner-independent-prior", count)
    c.operation_is("3A", "Collect owner-independent physical-action prior", 2 * len(bank), rate_unit="episodes")
    data, seeds = [], []
    for i, scene in enumerate(bank):
        for j, choice in enumerate(teacher.CONVENTIONS[scene.task]):
            c.guard()
            key = f"p3-prior-{i:03d}-{j}"
            path = c.root / "units" / key
            receipt = storage.sealed(c.root, key, verify=True)
            if receipt is None:
                result, rows = rollout(model, c.device, scene, choice, Fixed(j, c.seed(key + ":explore")),
                                       c.seed(key), phase="prior", train=True, retain=True)
                with storage.unit(c.root, key) as pending:
                    torch.save([pack(t) for t in rows], pending / "transitions.pt")
                    storage.write(pending / "summary.json", dict(seed=scene.seed, choice=choice, **result))
                c.fresh_work += 1
            rows = [unpack(t) for t in torch.load(path / "transitions.pt", weights_only=True)]
            data.extend(rows)
            seeds.append(scene.seed)
            c.done = i * 2 + j + 1
    if len(data) < 128:
        raise RuntimeError("Insufficient physical-action prior")
    return data, set(seeds)


def episode_key(c, tag, stage, index, training):
    rng = np.random.default_rng(c.seed(f"p3:scenario:{tag}:{stage}:{index}"))
    task = "dock" if stage.startswith("dock") else ("stop", "passage")[index % 2]
    scene = training[task][int(rng.integers(len(training[task])))]
    return task, scene, c.seed(f"p3:jitter:{tag}:{stage}:{index}:{scene.seed}")


def _stage_windows(total, size=CHUNK):
    for start in range(0, total, size):
        yield start, min(start + size, total)


def _accumulate(rows, *, private=False):
    clocks = [s for row in rows for s in row["service_s"]]
    values = dict(ticks=sum(r["ticks"] for r in rows), learned=sum(r["trained"] for r in rows),
                  attention=sum(r["monitored_s"] for r in rows),
                  simulated_s=sum(r["simulated_s"] for r in rows),
                  late=sum(r["late"] for r in rows), expiry=sum(r["lease_misses"] for r in rows),
                  invalid=sum(r["invalid"] for r in rows),
                  deadline=sum(r["reason"] == "deadline" for r in rows),
                  contact=sum(r["unsafe_contact"] or r["target_contact"] for r in rows),
                  delivered=sum(t["takeover"] and t["sampled"] for r in rows for t in r["trace"]),
                  p99_s=float(np.quantile(clocks, .99)) if clocks else None)
    if private:
        values.update(n=len(rows), correct=sum(r["success"] for r in rows),
                      common=sum(r["common_success"] for r in rows), choices=dict(Counter(
                          r["achieved"] or "none" for r in rows)))
    return values


def train(c, model, agent, *, tag, path, stage, training, owner, total, offset=0, issue_first=False):
    c.operation_is("3", f"{path}: {stage}", total, rate_unit="fresh ticks")
    rounds = []
    episode = 0
    for start, stop in _stage_windows(total):
        c.guard()
        key = f"{path}-{stage}-{start:04d}"
        folder = c.root / "units" / key
        cached = storage.sealed(c.root, key, verify=True)
        if cached is not None:
            if cached["first_episode"] != episode or cached["start"] != start or cached["stop"] != stop:
                raise RuntimeError("Stage resume indices disagree")
            agent.load_state_dict(torch.load(folder / "state.pt", weights_only=True, map_location="cpu"))
        else:
            began, rows, done = perf_counter(), [], start
            while done < stop:
                c.guard()
                task, scene, seed = episode_key(c, tag, stage, episode + len(rows), training)
                row, _ = rollout(model, c.device, scene, owner[task], agent, seed, train=True, teach=True,
                                 phase="dock" if stage.startswith("dock") else "teach", first_tick=offset + done,
                                 limit=min(30, stop - done), docking=task == "dock", issue_first=issue_first)
                if row["ticks"] <= 0:
                    raise RuntimeError("A Phase 3 training layout has no executable intervals")
                row.update(task=task, layout=scene.seed, requested=owner[task])
                rows.append(row)
                done += row["ticks"]
                c.done = done
                c.fresh_work += row["ticks"]
            cached = dict(first_episode=episode, start=start, stop=stop, rows=rows,
                          wall_s=perf_counter() - began, agent=agent.stats())
            with storage.unit(c.root, key) as pending:
                torch.save(agent.state_dict(), pending / "state.pt")
                storage.write(pending / "summary.json", cached)
        episode += len(cached["rows"])
        rounds.append(cached)
        c.done = stop
    rows = [r for group in rounds for r in group["rows"]]
    return dict(**_accumulate(rows), wall_s=sum(r["wall_s"] for r in rounds),
                clocks=[s for r in rows for s in r["service_s"]])


def assess(c, model, agent, *, key, tag, test, owner, tasks, choice_override=None):
    sealed = storage.sealed(c.root, key, verify=True)
    if sealed is not None:
        return sealed
    began = perf_counter()
    rows = []
    for task in tasks:
        for index, scene in enumerate(test[task]):
            c.guard()
            choice = (owner[task] if choice_override is None else choice_override[task])
            result, _ = rollout(model, c.device, scene, choice, agent, c.seed(f"p3:eval:{tag}:{scene.seed}:{index}"),
                                phase="evaluation", docking=task == "dock")
            rows.append(dict(task=task, requested=choice, layout=scene.seed, **result))
    groups = {task: _accumulate([r for r in rows if r["task"] == task], private=True) for task in tasks}
    sealed = dict(rows=rows, groups=groups, cost=_accumulate(rows), wall_s=perf_counter() - began)
    with storage.unit(c.root, key) as pending:
        storage.write(pending / "summary.json", sealed)
    return sealed


def rollup_evals(*panels):
    rows = [r for panel in panels for r in panel["rows"]]
    return dict(**_accumulate(rows), wall_s=sum(p["wall_s"] for p in panels),
                clocks=[s for r in rows for s in r["service_s"]])


def rate(panel, tasks, key="correct"):
    return float(np.mean([panel["groups"][t][key] / panel["groups"][t]["n"] for t in tasks]))


def private_metrics(before, after, generic_before, generic_after):
    return dict(ball_before=rate(before, ("stop", "passage")), ball=rate(after, ("stop", "passage")),
                dock_before=rate(before, ("dock",)), dock=rate(after, ("dock",)),
                old_before=rate(generic_before, ("stop", "passage"), "common"),
                old=rate(generic_after, ("stop", "passage"), "common"),
                contacts=after["cost"]["contact"] / len(after["rows"]))


def verify_trace(row):
    ids, captures = set(), set()
    for tick in row["trace"]:
        if tick["takeover"] and not tick["watched"]:
            return False
        if tick["sampled"]:
            if (not tick.get("accepted") or tick["capture"] != tick.get("delivered_capture")
                    or tick.get("sequence") in ids or tick["capture"] in captures):
                return False
            ids.add(tick["sequence"])
            captures.add(tick["capture"])
    return row["invalid"] == 0 and row["trained"] <= len(ids)
