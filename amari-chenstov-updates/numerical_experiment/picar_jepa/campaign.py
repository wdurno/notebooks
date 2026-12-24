"""Versioned, resumable Plan 23 experiment orchestration."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import signal
import time
import traceback

import numpy as np
import torch

from numerical_experiment.picar.storage import RunStore, _atomic_bytes
from numerical_experiment.picar_creativity.config import ROOT as PLAN22, SOURCE as FIX12
from numerical_experiment.picar_head_rank.reuse import receipt
from src.seeding import derive_component_seed

from .training import Windows, fit, fresh_model, restore_model


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "cache/numerical_experiment/picar/plan23/pilot-v1"
NOTEBOOK = PROJECT / "numerical_experiment/picar/plan23_results.ipynb"
SIZE = (160, 120)
PREP_PHASES = {"timing": "1C", "archive": "1B", "supplement": "1B", "probe-fit": "1B",
               "probe-test": "1B", "dev": "1C", "branches": "1F"}


class Pause(Exception):
    """Stop before the next uncommitted operation."""


def seed(role):
    return derive_component_seed(23002612, "plan23:" + role)


def read(path):
    return json.loads(path.read_text())


def publish(path, obj):
    _atomic_bytes(path, json.dumps(obj, allow_nan=False, sort_keys=True).encode())


def source_hash():
    hashes = {}
    for file in sorted(Path(__file__).parent.glob("*.py")):
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return hashes


def _safe(v):
    """RunStore checkpoints use tensors and primitive containers, not pickle classes."""
    if isinstance(v, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(v))
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: _safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    return v


def _numpy(v):
    if isinstance(v, torch.Tensor):
        return v.numpy()
    if isinstance(v, dict):
        return {k: _numpy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_numpy(x) for x in v]
    return v


def _create_episode(args):
    from .data import simulated_episode

    panel, i, variation, size = args
    layout = seed(f"layout:{panel}:{i}")
    difficulty = (0., .25, .5, .75, 1.)[i % 5]
    result = simulated_episode(layout, difficulty, seed(f"maneuver:{panel}:{i}"),
                               size=size, variation=variation)
    return result


def _coverage(episodes):
    profiles = defaultdict(int)
    dt, contact_time, stalled, turning, reversing = 0., 0., 0., 0, 0
    for e in episodes:
        profiles[str(e.get("source", "unknown"))] += len(e["dt"])
        dt += float(e["dt"].sum())
        metadata = e.get("metadata", {})
        contact_time += float(metadata.get("contact_seconds") or 0.)
        stalled += float(metadata.get("stalled_seconds") or 0.)
        turning += int((np.abs(e["action"][:, 2]) >= math.radians(8)).sum())
        reversing += int((e["action"][:, 3] < -.01).sum())
    return {"episodes": len(episodes), "layouts": len({int(e["seed"]) for e in episodes}),
            "transitions": sum(profiles.values()), "simulated_minutes": dt / 60,
            "source_counts": dict(profiles), "unsafe_contact_seconds": contact_time,
            "stalled_seconds": stalled,
            "turns_8deg": turning, "reverse_intervals": reversing,
            "maneuvers": dict(Counter(str(e.get("maneuver", "logged")) for e in episodes))}


def _accept_episode(e):
    n = len(e["dt"])
    if (e["rgb"].shape != (n + 1, SIZE[1], SIZE[0], 3) or e["rgb"].dtype != np.uint8
            or e["action"].shape != (n, 4) or e["geometry"].shape != (n + 1, 5)
            or not np.isfinite(e["action"]).all() or not np.isfinite(e["dt"]).all()
            or np.any(e["dt"] <= 0) or ("contact" in e and e["contact"].shape != (n,))):
        raise ValueError(f"invalid episode alignment: layout {e['seed']}")
    return e


def _small_subset(episodes, budget):
    from random import Random

    # Interleave randomized strata in proportion to the transition population.
    groups = defaultdict(list)
    for i, e in enumerate(episodes):
        key = (e.get("source"), round(float(e["difficulty"]) * 4),
               "reverse" if (e["action"][:, 3] < -.01).any() else
               "turn" if (np.abs(e["action"][:, 2]) > .14).any() else "other")
        groups[key].append(i)
    rng = Random(seed("nested-subset"))
    for g in groups.values():
        rng.shuffle(g)
    counts = {key: sum(len(episodes[i]["dt"]) for i in g) for key, g in groups.items()}
    total = sum(counts.values())
    taken = dict.fromkeys(groups, 0)
    result, n = [], 0
    while n < budget:
        choices = [k for k in groups if groups[k]]
        if not choices:
            break
        k = max(choices, key=lambda k: (n + 1) * counts[k] / total - taken[k])
        item = groups[k].pop()
        length = len(episodes[item]["dt"])
        n += length
        taken[k] += length
        result.append(item)
    return [episodes[i] for i in sorted(result)]


def _collect(args):
    return _accept_episode(_create_episode(args))


def points(episodes, maximum, role):
    rng = np.random.default_rng(seed(f"points:{role}"))
    groups = []
    for e in episodes:
        indices = np.arange(3, len(e["rgb"]) - 1)
        rng.shuffle(indices)
        groups.append([(e, int(i)) for i in indices if np.isfinite(e["geometry"][i, 3])])
    order = rng.permutation(len(groups))
    result = []
    for j in range(max(map(len, groups), default=0)):
        for i in order:
            if j < len(groups[i]):
                result.append(groups[i][j])
                if len(result) == maximum:
                    return result
    return result


def labels(panel):
    g = np.array([e["geometry"][i] for e, i in panel])
    prev = np.array([e["geometry"][i - 2, 4] for e, i in panel])
    dh = (g[:, 4] - prev + math.pi) % (2 * math.pi) - math.pi
    contact = [e["forward_contact"][i] if "forward_contact" in e else np.nan for e, i in panel]
    return np.column_stack((g[:, 3], g[:, :3], dh, contact))


def _probe_contact(args):
    from .data import probe_contact

    layout, difficulty, maneuver, step = args
    return probe_contact(layout, difficulty, maneuver, step, size=SIZE)


def _branch(args):
    from .evaluation import branch_case

    i = args
    return branch_case(seed(f"branch-layout:{i}"), (0., .5, 1.)[i % 3],
                       seed(f"branch-maneuver:{i}"), size=SIZE, topdown=i in (0, 1, 2))


@torch.inference_mode()
def features(model, panel, device, check):
    out = []
    for start in range(0, len(panel), 64):
        check()
        rgb = np.stack([e["rgb"][i - 2:i + 1] for e, i in panel[start:start + 64]])
        out.append(model.encode(torch.from_numpy(rgb).to(device)).flatten(1).cpu().numpy())
    return np.concatenate(out)


def probe_summary(results):
    rows = [{k: v for k, v in row.items() if k not in ("indices", "blocked_by_layout")}
            for row in results["rows"]]
    return {"rows": rows, "mean_blocked_log_loss": results["mean_blocked_log_loss"],
            "unavailable_budgets": results["unavailable_budgets"]}


class Campaign:
    def __init__(self, root, config, notebook, *, resume, initial_seconds=0.):
        self.root, self.config, self.notebook = root, config, notebook
        self.started = time.monotonic()
        self.clock_path = root / "progress.json"
        self.resume = resume
        self.completed = {}
        self.progress = read(self.clock_path) if resume and self.clock_path.exists() else {}
        self.previous = float(self.progress.get("elapsed_seconds", initial_seconds))
        self.progress.update(status="running", cap_hours=config["cap_hours"], phase="1A",
                             operation="startup", warnings=self.progress.get("warnings", []))
        self.last_write, self.last_report = -math.inf, -math.inf
        self.stop = False
        self.pool = nullcontext(None) if config["workers"] == 1 else ProcessPoolExecutor(
            config["workers"], mp_context=multiprocessing.get_context("spawn"))
        self.workers = None
        self.current = None

    def elapsed(self):
        return self.previous + time.monotonic() - self.started

    def warn(self, message):
        if message not in self.progress["warnings"]:
            print(message, flush=True)
            self.progress["warnings"].append(message)

    def heartbeat(self, *, force=False, report=False):
        now = time.monotonic()
        if force or now - self.last_write >= 10.:
            if self.current and (self.current.root / "progress.json").exists():
                self.progress["unit_progress"] = read(self.current.root / "progress.json")
            else:
                self.progress.pop("unit_progress", None)
            elapsed = self.elapsed()
            self.progress.update(elapsed_seconds=elapsed, elapsed_hours=elapsed / 3600,
                                 remaining_hours=max(0., self.config["cap_hours"] - elapsed / 3600),
                                 completed=list(self.completed))
            publish(self.clock_path, self.progress)
            self.last_write = now
        if self.notebook and (report or now - self.last_report >= 900.):
            from .report import render
            render(self.root, self.notebook)
            self.last_report = time.monotonic()

    def check(self):
        self.heartbeat()
        if self.stop or (self.root / "STOP").exists():
            raise Pause("operator requested stop")
        if self.elapsed() >= (self.config["cap_hours"] * 3600 - self.config["reserve_seconds"]):
            raise Pause("active compute reserve reached")

    def unit(self, key, phase, kind, settings, work):
        folder = self.root / "units" / key
        cfg = {"schema": 1, "key": key, "campaign": self.config, "settings": settings}
        with RunStore(folder, cfg, resume=folder.exists() and self.resume,
                      metadata={"phase": phase, "operation": key},
                      checkpoint_policy="journal-v1", reserve_bytes=self.config["reserve_bytes"]) as store:
            if not store.completed:
                change = self.progress.get("phase") != phase
                self.progress.update(phase=phase, operation=key)
                self.current = store
                self.heartbeat(force=True, report=change)
                self.check()
                tick = time.monotonic()
                summary = work(store)
                seconds = time.monotonic() - tick
                if store.load_checkpoint(trusted=True) is None:
                    store.checkpoint({"done": True})
                store.complete({"kind": kind, "key": key, "phase": phase,
                                "condition": settings.get("condition"), "seed": settings.get("seed"),
                                "active_seconds": seconds, **summary})
                self.current = None
                print(f"Sealed {key} ({seconds:.1f} s)", flush=True)
            row = read(folder / "summary.json")
            self.completed[key] = row
            self.heartbeat(force=True, report=kind != "data" or key in ("corpus", "final-audit"))
            return row

    def saved(self, key):
        from numerical_experiment.picar_head_rank.reuse import load_state
        return load_state(self.root / "units" / key)

    def sim_shard(self, panel, shard, count):
        key = f"data-{panel}-{shard:04d}"
        self.unit(key, PREP_PHASES[panel], "data", {"panel": panel, "shard": shard, "count": count},
                  lambda s: self._make_shard(s, panel, shard, count))
        return _numpy(self.saved(key)["episodes"])

    def _make_shard(self, store, panel, shard, count):
        state = store.load_checkpoint(trusted=True)
        state = state or {"episodes": []}
        tasks = [(panel, shard * count + i, "mixed", SIZE) for i in range(count)]
        for start in range(len(state["episodes"]), count, 8):
            self.check()
            batch = tasks[start:start + 8]
            results = map(_collect, batch) if self.workers is None else self.workers.map(_collect, batch)
            state["episodes"].extend(_safe(list(results)))
            store.checkpoint(state, progress={"step": len(state["episodes"]), "total": count})
        return {"panel": panel, **_coverage(_numpy(state["episodes"]))}

    def archive(self):
        from .data import archive_episodes

        if (self.root / "units/archive-inventory/COMPLETED").is_file():
            manifest = self.unit("archive-inventory", "1B", "data", {}, lambda _: {})
            return [e for i in range(manifest["shards"])
                    for e in _numpy(self.saved(f"data-archive-{i:04d}")["episodes"])]
        episodes = []
        # Restartable shards: still walk the frozen inventory on resume, never refit sealed data.
        pending = []
        start = 0
        audit = {}
        for e in archive_episodes(Path(self.config["archive"]), size=SIZE, audit=audit):
            self.check()
            pending.append(_accept_episode(e))
            if len(pending) == 32:
                episodes.extend(self._archive_shard(start, pending))
                pending, start = [], start + 1
        if pending:
            episodes.extend(self._archive_shard(start, pending))
            start += 1
        if audit["unusable_rows"]:
            self.warn(f"Excluded {audit['unusable_rows']} archive intervals after frame/clock verification.")
        self.unit("archive-inventory", "1B", "data", {}, lambda store: {
            "shards": start, **{k: v for k, v in audit.items() if k != "rejections"},
            "coverage": _coverage(episodes), "rejected_examples": audit["rejections"][:5]})
        return episodes

    def _archive_shard(self, index, episodes):
        key = f"data-archive-{index:04d}"

        def save(store):
            if store.load_checkpoint(trusted=True) is None:
                store.checkpoint({"episodes": _safe(episodes)}, progress={"episodes": len(episodes)})
            return {"panel": "archive", **_coverage(episodes)}

        self.unit(key, "1B", "data", {"shard": index, "count": len(episodes)}, save)
        return _numpy(self.saved(key)["episodes"])

    def train(self, key, condition, block, train, dev, width, weight, steps, batch_size, phase="1D"):
        identities = [[e.get("source"), int(e["seed"]), e.get("episode_id"), len(e["dt"])]
                      for e in train]
        label = key.removeprefix("fit-").rsplit("-", 1)[0] if phase == "1D" else f"{condition}, d={width}"
        settings = {"condition": label, "seed": block, "width": width, "lambda": weight,
                    "steps": steps, "batch": batch_size,
                    "data_identity": hashlib.sha256(json.dumps(identities).encode()).hexdigest()}
        project_device = self.config["device"]
        return self.unit(key, phase, "training", settings, lambda store: {
            **fit(store, Windows(train), Windows(dev), width=width, conditioned=condition != "B",
                  weight=weight, batch_size=batch_size, steps=steps, device=project_device,
                  init_seed=seed(f"model:{block}"), shuffle_seed=seed(f"batch:{block}"),
                  sketch_seed=seed(f"sigreg:{block}"), projections=self.config["projections"],
                  group_size=8 if self.config["smoke"] else 64, check=self.check),
            "data": _coverage(train),
        })

    def incumbent(self, key, panel, phase):
        from .incumbent import extract

        available = (Path(self.config["fix12"]) / "orchestration/COMPLETED").is_file()
        if self.config["smoke"] or not available:
            if not self.config["smoke"]:
                self.warn("Fix 12 source unavailable; no frozen Qwen comparisons.")
            return None

        def work(store):
            return extract(store, panel, source_root=Path(self.config["fix12"]),
                           model_path=self.config["model_path"], offline=self.config["offline"],
                           seed=seed("D1-projection"), check=self.check)

        try:
            return self.unit(key, phase, "incumbent", {"observations": len(panel)}, work)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            self.current = None
            self.warn(f"Frozen Qwen feature pass unavailable ({type(exc).__name__}): {str(exc)[:240]}")
            traceback.print_exc(limit=4)
            return None

    def probe(self, key, condition, block, fit_panel, test_panel, source, *, budgets, phase="1E"):
        from .evaluation import probe_curves

        def work(store):
            x = source(fit_panel + test_panel)
            cut = len(fit_panel)
            vis = [e.get("visible", np.full(len(e["rgb"]), np.nan))[i] for e, i in test_panel]
            result = probe_curves(x[:cut], labels(fit_panel), [e["seed"] for e, _ in fit_panel],
                                  x[cut:], labels(test_panel), [e["seed"] for e, _ in test_panel],
                                  budgets=budgets, seed=seed("probe-nested"), regularization=.1,
                                  test_visible=vis, test_difficulty=[e["difficulty"] for e, _ in test_panel],
                                  test_fully_obstructed=[e["metadata"].get("all_straight_approaches_blocked", np.nan)
                                                        for e, _ in test_panel])
            store.checkpoint({"probe": result})
            return {"probe": probe_summary(result), "mean_blocked_log_loss": result["mean_blocked_log_loss"]}

        row = self.unit(key, phase, "probe", {"condition": condition, "seed": block,
            "budgets": list(budgets), "fit_n": len(fit_panel), "test_n": len(test_panel)}, work)
        return row

    def paired(self, candidate, reference, block, budgets):
        from .evaluation import compare_probe_curves

        label = f"{candidate} - {reference}"
        key = f"paired-{candidate}-{reference}-{block}"

        def work(store):
            a = self.saved(f"probe-{candidate}-{block}")["probe"]
            b = self.saved(f"probe-{reference}-{block}")["probe"]
            result = compare_probe_curves(a, b, reference_budget=budgets[-1],
                                          seed=seed("layout-resample"))
            metric = result["mean_blocked_log_loss_difference"]
            ci = metric["ci95"] or [None, None]
            cross = result["crossing"]
            note = "; ".join(f"{k}: {cross[k]['budget'] or cross[k]['status']}"
                             for k in ("candidate", "reference"))
            # String keys keep JSON and checkpoint schemas consistent.
            result["by_budget"] = {str(k): v for k, v in result["by_budget"].items()}
            store.checkpoint({"paired": result})
            return {"paired": [{"comparison": label, "metric": "Mean blocked log loss",
                                "difference": metric["mean"], "ci_low": ci[0], "ci_high": ci[1],
                                "n_layouts": metric["layouts"], "note": note}]}

        self.unit(key, "1E", "paired", {"condition": candidate, "seed": block}, work)

    def contact_labels(self, fit_panel, test_panel):
        def work(store):
            saved = store.load_checkpoint(trusted=True) or {"contact": []}
            panel = fit_panel + test_panel
            for start in range(len(saved["contact"]), len(panel), 32):
                self.check()
                batch = [(e["seed"], e["difficulty"], e["metadata"]["maneuver_seed"], i)
                         for e, i in panel[start:start + 32]]
                results = map(_probe_contact, batch) if self.workers is None else self.workers.map(_probe_contact, batch)
                saved["contact"].extend(results)
                store.checkpoint(saved, progress={"step": len(saved["contact"]), "total": len(panel)})
            return {"labeled": sum(c is not None for c in saved["contact"]),
                    "positives": sum(c is True for c in saved["contact"]), "total": len(panel)}

        self.unit("contact-labels", "1E", "data",
                  {"fit": len(fit_panel), "test": len(test_panel)}, work)
        for (e, i), value in zip(fit_panel + test_panel, self.saved("contact-labels")["contact"], strict=True):
            if "forward_contact" not in e:
                e["forward_contact"] = np.full(len(e["rgb"]), np.nan)
            if value is not None:
                e["forward_contact"][i] = float(value)

    def branches(self, offset, count, blocks, label):
        from .evaluation import compare_branch_scores, score_branches

        def collect(store):
            saved = store.load_checkpoint(trusted=True) or {"cases": []}
            for start in range(len(saved["cases"]), count, 8):
                self.check()
                indices = range(offset + start, offset + min(count, start + 8))
                cases = list(map(_branch, indices) if self.workers is None else self.workers.map(_branch, indices))
                saved["cases"].extend(_safe(cases))
                store.checkpoint(saved, progress={"step": len(saved["cases"]), "total": count})
            return {"layouts": count}

        key = f"branch-panel-{label}"
        self.unit(key, "1F", "data", {"offset": offset, "count": count}, collect)
        cases = _numpy(self.saved(key)["cases"])
        if len({e["layout_seed"] for e in cases}) != count:
            raise ValueError("duplicate layouts in branch panel")
        if label == "extension":
            cases = _numpy(self.saved("branch-panel-core")["cases"]) + cases
        for block in blocks:
            for condition in ("B-large", "C-large", "C-small"):
                self.check()
                model = restore_model(self.saved(f"fit-{condition}-{block}"), self.config["device"])
                self.unit(f"branch-{label}-{condition}-{block}", "1F", "branch",
                          {"condition": condition, "seed": block, "panel": label},
                          lambda store: self._branch_score(store, score_branches, model, cases,
                              record=label == "core" and condition == "C-large" and block == 0))

            def compare(store):
                a = self.saved(f"branch-{label}-C-large-{block}")["score"]
                b = self.saved(f"branch-{label}-B-large-{block}")["score"]
                result = compare_branch_scores(a, b, seed=seed("branch-layout-resample"))
                store.checkpoint(result)
                paired = []
                for h, d in result["horizons"].items():
                    ci = d["ci95"] or [None, None]
                    paired.append({"comparison": "C-large - B-large", "metric": f"{h}s assignment ({label})",
                                   "difference": d["mean"], "ci_low": ci[0], "ci_high": ci[1],
                                   "n_layouts": d["layouts"], "note": "Conditional on observed future pairs"})
                return {"paired": paired}

            self.unit(f"branch-paired-{label}-{block}", "1F", "paired", {"condition": "C-large", "seed": block}, compare)

    def _branch_score(self, store, score, model, cases, *, record):
        saved = store.load_checkpoint(trusted=True)
        if saved is None:
            result = score(model, cases, self.config["device"], seed=seed("branch-scoring"))
            media = []
            if record:
                from .gallery import write
                try:
                    media = write(store.root, cases, result)
                    for row in media:
                        row["sha256"] = hashlib.sha256((store.root / row["path"]).read_bytes()).hexdigest()
                except (OSError, ValueError) as exc:
                    self.warn(f"Branch examples could not be rendered: {exc}")
            saved = {"score": _safe(result), "recordings": media}
            store.checkpoint(saved)
        result = saved["score"]
        return {"branches": {"horizons": result["horizons"]}, "recordings": saved["recordings"]}

    def closeout(self, blocks):
        conclusions = []
        for k in blocks:
            p = self.completed[f"paired-C-large-B-large-{k}"]["paired"][0]
            if p["difference"] is not None:
                conclusions.append(f"Seed {k}: C minus B mean held-out blocked-route log loss "
                                   f"{p['difference']:+.4f} (negative favors C); {p['note']}.")
            panel = "extension" if f"branch-extension-C-large-{k}" in self.completed else "core"
            s = self.completed.get(f"branch-{panel}-C-large-{k}", {})
            h = s.get("branches", {}).get("horizons", {}).get("3", {})
            if h.get("match", {}).get("mean") is not None:
                conclusions.append(f"Seed {k}, 3 seconds: C matched {h['match']['mean']:.1%} versus "
                                   f"{h['permuted_match']['mean']:.1%} with permuted controls, on "
                                   f"{h['eligible_pairs']}/{h['total_pairs']} eligible pairs.")
        if not conclusions:
            conclusions.append("This panel did not support a complete probe or dynamics contrast.")
        conclusions.append("Probe-label differences are conditional on the shared pretraining corpus "
                           "and do not show autonomous navigation or savings on physical robots.")
        return conclusions

    def run(self):
        smoke = self.config["smoke"]
        cap = self.config["cap_hours"] * 3600
        device = self.config["device"]
        start = time.monotonic()
        with self.pool as self.workers:
            first = self.sim_shard("timing", 0, 8 if smoke else 32)
            dev = self.sim_shard("dev", 0, 12 if smoke else 48)
            if not smoke and _coverage(first)["reverse_intervals"] == 0:
                self.warn("Timing shard did not visit reverse maneuvers; check collection coverage.")
            devfit, devtest = points(dev[::2], 256, "dev-fit"), points(dev[1::2], 256, "dev-test")
            batch = 8 if smoke else 64
            widths = (16,) if smoke else (16, 32, 64)
            candidates = []
            for width in widths:
                values, ranks, costs = [], [], []
                for condition in ("B", "C"):
                    key = f"calibration-{condition}-{width}"
                    row = self.train(key, condition, 91, first, dev, width, .1,
                                     8 if smoke else 192, batch, "1C")
                    model = restore_model(self.saved(key), device)
                    scored = self.probe(f"dev-probe-{condition}-{width}", condition, 91,
                                        devfit, devtest, lambda p: features(model, p, device, self.check),
                                        budgets=(16,) if smoke else (128,), phase="1C")
                    values.append(scored["mean_blocked_log_loss"])
                    ranks.append(row["history"][-1]["effective_rank"] / width)
                    costs.append(row["seconds"] / row["steps"])
                cost = float(np.mean(values)) if all(v is not None for v in values) else None
                candidates.append({"width": width, "loss": cost, "rank_fraction": min(ranks),
                                   "step_seconds": max(costs)})

            old_trial = self.incumbent("incumbent-timing", devtest[:24], "1C")
            active_key = "allocation"

            def allocate(store):
                usable = [r for r in candidates if r["rank_fraction"] >= .25 and r["loss"] is not None]
                if not usable:
                    self.warn("No latent width met the development rank/probe check; results remain exploratory.")
                selected = min(usable or candidates,
                               key=lambda r: ((r["loss"] if r["loss"] is not None else math.inf)
                                              + (.01 if r["width"] != 32 else 0.), -r["rank_fraction"]))
                sim_row = self.completed["data-timing-0000"]
                sim_s = sim_row["active_seconds"] / max(1, sim_row["transitions"])
                qwen_s = old_trial["feature_seconds"] / old_trial["observations"] if old_trial else 0.
                steps = 16 if smoke else 3200
                supplemental = 160 if smoke else 50_000
                core_s = min(10 * 3600, cap) - self.elapsed() - self.config["reserve_seconds"]
                projected = supplemental * sim_s + 3 * steps * selected["step_seconds"] + 2000 * qwen_s
                projection_floor = 1.25 * projected + 1200.
                if projection_floor > core_s and not smoke:
                    ratio = max(.3, min(1., core_s / projection_floor))
                    supplemental = max(12_000, int(supplemental * ratio))
                    steps = max(1200, int(steps * ratio))
                    self.warn("Reduced common training steps and supplemental generation to fit the measured forecast.")
                extension_s = max(0., cap - 10 * 3600)
                # Cost planning is blind to final outcomes and leaves room for probing/reporting.
                per_block = 3 * steps * selected["step_seconds"] * 1.4 + 180.
                blocks = min(3, 1 + int(min(5 * 3600, extension_s) / per_block))
                result = {"selected": selected, "candidates": candidates, "weight": .1,
                          "supplemental": supplemental, "steps": steps, "blocks": blocks,
                          "extra_source": extension_s > 0, "branch_layouts": 4 if smoke else 64,
                          "extra_branch_layouts": 64 if extension_s > 0 else 0,
                          "timings": {"sim_seconds_per_interval": sim_s, "qwen_seconds_per_example": qwen_s,
                                      "fit_seconds_per_update": selected["step_seconds"]}}
                store.checkpoint(result)
                return result

            allocation = self.unit(active_key, "1C", "allocation", {}, allocate)
            total = allocation["supplemental"]
            width, weight, steps = allocation["selected"]["width"], allocation["weight"], allocation["steps"]
            rates = allocation["timings"]
            self.progress["forecast"] = {"Unlabeled supplemental transitions": total,
                "Updates per fit": steps, "Matched seed blocks": allocation["blocks"],
                "Measured intervals/s": round(1 / max(1e-6, rates["sim_seconds_per_interval"]), 1),
                "Qwen seconds/point": round(rates["qwen_seconds_per_example"], 3)}
            self.progress["forecast_hours"] = round(self.elapsed() / 3600 + (
                1.25 * (total * rates["sim_seconds_per_interval"] + 2000 * rates["qwen_seconds_per_example"]
                        + (3 * allocation["blocks"] + int(allocation["extra_source"]) * allocation["blocks"])
                        * steps * rates["fit_seconds_per_update"]) + (0 if smoke else 1200)) / 3600, 2)
            self.heartbeat(force=True, report=True)
            archive = [] if smoke else self.archive()
            supplemental = list(first)
            shard = 0
            n = sum(len(e["dt"]) for e in supplemental)
            while n < total:
                new = self.sim_shard("supplement", shard, 8 if smoke else 48)
                supplemental.extend(new)
                n += sum(len(e["dt"]) for e in new)
                shard += 1
            large = archive + supplemental
            usable_archive = sum(len(e["dt"]) for e in archive)
            small = _small_subset(large, 64 if smoke else min(10_000, usable_archive or 10_000))
            panels = {}
            for role, requested, shard_count, max_samples in (
                    ("probe-fit", 3 if not smoke else 1, 32 if not smoke else 8, 1200 if not smoke else 32),
                    ("probe-test", 2 if not smoke else 1, 32 if not smoke else 8, 720 if not smoke else 24)):
                panel_eps = [e for i in range(requested) for e in self.sim_shard(role, i, shard_count)]
                panels[role] = points(panel_eps, max_samples, role)
            fit_panel, test_panel = panels["probe-fit"], panels["probe-test"]
            groups = [large, dev, [e for e, _ in fit_panel], [e for e, _ in test_panel]]
            overlaps = [set(int(e["seed"]) for e in g) for g in groups]
            if any(x & y for i, x in enumerate(overlaps) for y in overlaps[i + 1:]):
                raise ValueError("training, dev, probe fit and probe test layout leakage")
            budgets = (8, 16, 24) if smoke else (32, 64, 128, 256, 512, 1024)
            if not smoke and len(fit_panel) < budgets[-1]:
                self.warn("Probe fit panel is too small for the largest label budget.")
            self.unit("corpus", "1B", "data", {"shards": shard}, lambda _: {
                "coverage": [{"split": role, **_coverage(eps)} for role, eps in
                             (("archive", archive), ("supplemental", supplemental),
                              ("large", large), ("small", small), ("development", dev))],
                "probe_fit_points": len(fit_panel), "probe_test_points": len(test_panel)})
            self.contact_labels(fit_panel, test_panel)
            qwen = self.incumbent("incumbent", fit_panel + test_panel, "1D")
            if qwen:
                old = self.saved("incumbent")
                for key in ("D1", "D2"):
                    self.probe(f"probe-{key}-0", key, None, fit_panel, test_panel,
                               lambda _, k=key: torch.stack(old[k]).numpy(), budgets=budgets)
                del old

            def block(block_id, source=False):
                for condition, name, data in (("B", "B-large", large), ("C", "C-large", large),
                                               ("C", "C-small", small)):
                    if not source:
                        self.train(f"fit-{name}-{block_id}", condition, block_id,
                                   data, dev, width, weight, steps, batch)
                        model = restore_model(self.saved(f"fit-{name}-{block_id}"), device)
                        self.probe(f"probe-{name}-{block_id}", name, block_id, fit_panel, test_panel,
                                   lambda p: features(model, p, device, self.check), budgets=budgets)
                if source:
                    size = sum(len(e["dt"]) for e in small)
                    archive_small = _small_subset(archive, size)
                    self.train(f"fit-C-archive-{block_id}", "C", block_id,
                               archive_small, dev, width, weight, steps, batch)
                    model = restore_model(self.saved(f"fit-C-archive-{block_id}"), device)
                    self.probe(f"probe-C-archive-{block_id}", "C-archive", block_id, fit_panel, test_panel,
                               lambda p: features(model, p, device, self.check), budgets=budgets)
                    self.paired("C-small", "C-archive", block_id, budgets)
                else:
                    self.paired("C-large", "B-large", block_id, budgets)
                    self.paired("C-small", "C-large", block_id, budgets)
                    if block_id == 0:
                        baseline = fresh_model(width, False, seed("model:0"), device).eval()
                        self.probe("probe-A-0", "A", None, fit_panel, test_panel,
                                   lambda p: features(baseline, p, device, self.check), budgets=budgets)

            block(0)
            self.branches(0, allocation["branch_layouts"], [0], "core")
            # Do not open a block whose preflight forecast no longer fits.
            for k in range(1, allocation["blocks"]):
                if self.elapsed() + (steps * rates["fit_seconds_per_update"] * 5 + 300
                                     + self.config["reserve_seconds"]) > cap:
                    self.warn("Skipped an optional replication block to preserve closeout time.")
                    break
                block(k)
            blocks_done = [k for k in range(allocation["blocks"]) if f"paired-C-large-B-large-{k}" in self.completed]
            for k in blocks_done:
                if (allocation["extra_source"] and archive and self.elapsed() + (
                    steps * rates["fit_seconds_per_update"] * 1.6 + 300 + self.config["reserve_seconds"]) < cap):
                    block(k, source=True)
            extra = allocation["extra_branch_layouts"]
            if extra and self.elapsed() + self.config["reserve_seconds"] + 900 < cap:
                self.branches(allocation["branch_layouts"], extra, blocks_done, "extension")
            self.unit("final-audit", "1F", "audit", {}, lambda _: {
                "training_layouts": len(overlaps[0]), "test_layouts": len(overlaps[3]),
                "paired_blocks": len(blocks_done), "layout_overlap": False,
                "transitions": sum(len(e["dt"]) for e in large), "status": "passed",
                "conclusions": self.closeout(blocks_done),
                "invocation_seconds": time.monotonic() - start})


def parse(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "smoke", "status", "stop", "report"])
    p.add_argument("--root", type=Path)
    p.add_argument("--notebook", type=Path)
    p.add_argument("--archive", type=Path, default=PLAN22)
    p.add_argument("--fix12", type=Path, default=FIX12)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--clear-stop", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cap-hours", type=float, choices=[10, 18], default=10.)
    p.add_argument("--preflight-seconds", type=float, default=0.)
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    smoke = args.command == "smoke"
    root = (args.root or (ROOT.parent / "smoke-v1" if smoke else ROOT)).resolve()
    notebook = args.notebook.resolve() if args.notebook else (root / "smoke.ipynb" if smoke else NOTEBOOK)
    if args.command == "status":
        print(json.dumps(read(root / "progress.json"), indent=2))
        return
    if args.command == "stop":
        if not (root / "orchestration/config.json").is_file():
            raise ValueError("no existing campaign at " + str(root))
        if (root / "orchestration/COMPLETED").exists():
            print("Already sealed; no stop needed.")
            return
        publish(root / "STOP", {"requested_at": time.time()})
        return
    if args.command == "report":
        from .report import render
        render(root, notebook)
        return
    previous = root / "orchestration/config.json"
    if args.resume and previous.is_file():
        config = read(previous)["campaign"]
        if source_hash() != config["source_sha256"]:
            raise ValueError("Plan 23 source changed; use a separately versioned campaign")
        if config["smoke"] != smoke:
            raise ValueError("resume with the original run/smoke command")
    else:
        archive, fix12 = args.archive.resolve(), args.fix12.resolve()
        config = {"schema": 1, "source_sha256": source_hash(), "smoke": smoke,
                  "seed": seed("master"), "archive": str(archive), "fix12": str(fix12),
                  "archive_parent": None if smoke else receipt(archive / "orchestration")["manifest_sha256"],
                  "fix12_parent": receipt(fix12 / "orchestration")["manifest_sha256"] if
                                      not smoke and (fix12 / "orchestration/COMPLETED").is_file() else None,
                  "device": args.device or ("cpu" if smoke else "cuda"),
                  "model_path": str(args.model_path.resolve()) if args.model_path else None,
                  "offline": args.offline, "workers": 1 if smoke else args.workers,
                  "projections": 64 if smoke else 1024, "cap_hours": args.cap_hours,
                  "reserve_seconds": 60 if smoke else 1800,
                  "reserve_bytes": 250_000_000 if smoke else 15 * 2**30}
    if not smoke:
        for name in ("archive", "fix12"):
            if config[f"{name}_parent"] is not None:
                value = receipt(Path(config[name]) / "orchestration")["manifest_sha256"]
                if value != config[f"{name}_parent"]:
                    raise ValueError(f"sealed {name} parent changed")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Plan 23 requires working CUDA for this allocation")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    if config["workers"] < 1:
        raise ValueError("at least one collection worker is required")
    free = shutil.disk_usage(root if root.exists() else PROJECT).free
    if free < config["reserve_bytes"] + (0 if smoke else 10 * 2**30):
        raise RuntimeError("insufficient space for the corpus and storage reserve")
    with RunStore(root / "orchestration", {"campaign": config}, resume=args.resume,
                  checkpoint_policy="journal-v1", reserve_bytes=config["reserve_bytes"]) as control:
        if control.completed:
            print("Plan 23 is sealed; use the report command to refresh the notebook.")
            return
        if args.clear_stop:
            (root / "STOP").unlink(missing_ok=True)
        runner = Campaign(root, config, notebook, resume=args.resume, initial_seconds=args.preflight_seconds)

        def request_stop(signum, frame):
            runner.stop = True

        handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            runner.heartbeat(force=True, report=True)
            runner.run()
            runner.progress.update(status="completed", phase="1F", operation="final-audit", forecast_hours=0.)
            final = {"status": "completed", "active_seconds": runner.elapsed(),
                     "units": list(runner.completed), "audit": runner.completed["final-audit"]}
            control.checkpoint(final)
            control.complete(final)
        except Pause as exc:
            runner.progress.update(status="paused")
            runner.warn(str(exc))
        except Exception as exc:
            runner.progress.update(status="error")
            runner.warn(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            runner.current = None
            runner.heartbeat(force=True, report=True)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
