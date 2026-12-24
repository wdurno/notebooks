"""Plan 21 fitted assets: one shared random start, one likelihood Fisher per arm."""

import math
import time

import torch
from torch.func import functional_call

from mnist_experiment.fisher_memory.control import StopRequested
from mnist_experiment.fisher_memory.initialize import cpu_tree
from mnist_experiment.fisher_memory_grid_registration import data as grid_data
from mnist_experiment.fisher_memory_grid_registration.curvature import gaussian_nll, reference_fisher
from mnist_experiment.fisher_memory_grid_registration.learner import initial_state
from mnist_experiment.fisher_memory_grid_registration.model import flat_prediction
from mnist_experiment.fisher_memory_grid_registration.runner import panel_metrics, predict
from mnist_experiment.fisher_memory_regression.config import content_hash
from mnist_experiment.fisher_memory_regression.runtime import read_json, synchronize
from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices
from mnist_experiment.rotated_mnist.transform import tensor_content_hash

from . import PROTOCOL
from .data import TARGET_RANK_RTOL, auxiliary_schedule, matched_bank
from .initialization_diagnostics import (
    PILOT_EPSILONS, finite_json, gradient_check, pilot_batch, summarize_pilot,
)
from .numerics import TargetOracle, penalty, prepare_target_oracle


ASSET_SCHEMA = 1
SEED_NAMES = ("matching", "queries", "support", "support_reserve", "initial_compression")


def encode(model, layout, theta, inputs):
    """The head_r1 encoder is an ordinary sequential CNN, with no STM factors."""
    params = {name.removeprefix("features."): value
              for name, value in layout.unflatten_named(theta).items() if name.startswith("features.")}
    return functional_call(model.features, params, inputs, strict=True).flatten(1)


def _query_features(corners):
    ii, ij, ji, jj = corners.unbind(1)

    def pairs(a, b, c, d):
        return torch.stack((a, b), dim=1).flatten(0, 1), torch.stack((c, d), dim=1).flatten(0, 1)

    return pairs(ii, ji, ij, jj), pairs(ii, ij, ji, jj)


def _auxiliary_inputs(model, layout, theta, data, support_ids, query_ids, arm):
    x, y, bank = data["pretrain_x"], data["pretrain_y"], data["matched_bank"]
    support_x = x[support_ids]
    m = len(support_x)
    if arm in "BC":
        return encode(model, layout, theta, support_x.to(theta)), None, None, None, None, None
    corners = bank.corners(x, query_ids)
    inputs = torch.cat((support_x, corners.flatten(0, 1)))
    features = encode(model, layout, theta, inputs.to(theta))
    horizontal, vertical = _query_features(features[m:].reshape(len(query_ids), 4, -1))
    if arm in "DE":
        return features[:m], horizontal, vertical, None, None, None
    oracle = prepare_target_oracle(y[support_ids], rank_rtol=TARGET_RANK_RTOL)
    oracle = TargetOracle(oracle.q.to(theta.device), oracle.r.to(theta.device))
    return (features[:m], horizontal, vertical, y[support_ids].to(theta.device),
            bank.gaps(y, query_ids).to(theta.device), oracle)


class InitializationMixin:
    """Fit and seal an arm-specific asset using the grid runner's asset interface."""

    def _elfving_data(self, family, replica, partition, cfg_hash, seeds):
        cfg = self.cfg
        key = (self.source, family, replica, partition, cfg_hash, self.blur_max)
        cache = getattr(self, "_elfving_data_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1:]
        # Release the preceding block before allocating another bank of grids.
        self._elfving_data_cache = self._elfving_schedule_cache = None
        started = time.perf_counter()
        plan = grid_data.plan_data(self.source, cfg, family, replica, partition)
        plan_hash = content_hash(plan)
        nominal = grid_data.materialize(self.source, cfg, plan, check_stop=self.check)
        data = grid_data.contextualize(nominal, cfg, self.blur_max, check_stop=self.check)
        crossing_started = time.perf_counter()
        bank = matched_bank(self.source, plan["initialization_ids"], plan["initialization_transforms"],
                            seeds["matching"], self.check)
        data["matched_bank"] = bank
        crossing_seconds = time.perf_counter() - crossing_started
        stream_seconds = nominal["render_seconds"]["stream"] + data.get("stream_blur_seconds", 0.)
        shared = dict(crossing_seconds=crossing_seconds, stream_seconds=stream_seconds,
                      seconds=max(0., time.perf_counter() - started - stream_seconds))
        self._elfving_data_cache = key, plan_hash, nominal, data, shared
        return self._elfving_data_cache[1:]

    def _elfving_schedule(self, data, plan_hash, settings, steps, seeds):
        key = (plan_hash, settings["support_size"], settings["query_rectangles"], steps)
        cache = getattr(self, "_elfving_schedule_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1:]
        started = time.perf_counter()
        schedule = auxiliary_schedule(data["matched_bank"].rows, data["pretrain_y"], *key[1:],
                                      query_seed=seeds["queries"], support_seed=seeds["support"],
                                      reserve_seed=seeds["support_reserve"], check=self.check)
        digest = content_hash(dict(rows=tensor_content_hash(data["matched_bank"].rows),
                                   support=tensor_content_hash(schedule.supports),
                                   queries=tensor_content_hash(schedule.queries)))
        self._elfving_schedule_cache = key, schedule, digest, time.perf_counter() - started
        return self._elfving_schedule_cache[1:]

    def assets(self, family, replica, partition):
        cfg, store = self.cfg, self.store
        base_family = family.split("--", 1)[0]
        arm, strength, epsilon, cadence = self.arm, float(self.strength), float(self.epsilon), self.cadence
        measure = getattr(self, "measure_ratios", False)
        if (arm not in tuple("ABCDEFG") or not math.isfinite(strength) or strength < 0
                or (arm == "A" and strength != 0) or not math.isfinite(epsilon) or epsilon < 0
                or type(cadence) is not int or cadence < 1 or (measure and arm != "A")):
            raise ValueError("invalid Plan 21 initialization treatment")
        knobs = getattr(self, "preparation", None) or {}
        settings = dict(support_size=knobs.get("support_size", 64 if cfg.smoke else 256),
                        query_rectangles=knobs.get("query_rectangles", 2 if cfg.smoke else 16),
                        variance_floor=float(knobs.get("variance_floor", 1e-8)),
                        target_rank_rtol=TARGET_RANK_RTOL)
        if (any(type(settings[name]) is not int or settings[name] < 1
                for name in ("support_size", "query_rectangles"))
                or not math.isfinite(settings["variance_floor"]) or settings["variance_floor"] <= 0):
            raise ValueError("invalid Plan 21 auxiliary batch settings")
        treatment = dict(arm=arm, strength=strength, epsilon=epsilon, cadence=cadence, measure_ratios=measure)
        backend = getattr(self, "compression_backend", "exact_cpu")
        seeds = {name: cfg.seed_for(base_family, replica, name if name == "initial_compression"
                                  else f"elfving:{name}") for name in SEED_NAMES}
        cfg_hash = content_hash(cfg.mapping())
        plan_hash, nominal, data, shared = self._elfving_data(base_family, replica, partition, cfg_hash, seeds)
        plan = nominal["plan"]
        epochs, rank = self.init_epochs, self.archive_rank
        batches = math.ceil(cfg.init_size / cfg.init_batch)
        total = batches * epochs
        visits = math.ceil(total / cadence)
        schedule, schedule_hash, schedule_seconds = self._elfving_schedule(data, plan_hash, settings, visits, seeds)
        session_started = time.perf_counter()
        model, layout = self._model(family, replica)
        ltm, stm = memory_indices(layout)
        random_start = layout.flatten_module(model, detach=True).cpu()
        if model.stm_config != "head_r1" or bool(model.classifier.lora_B.detach().any()):
            raise ValueError("Plan 21 requires an unfitted head_r1 model with zero STM contribution")
        identity = getattr(store, "identity", {})
        metadata = dict(kind="elfving_assets", protocol=PROTOCOL, schema_version=ASSET_SCHEMA,
                        family=base_family, replica=replica, partition=partition, **treatment,
                        plan_hash=plan_hash, schedule_hash=schedule_hash, config_hash=cfg_hash,
                        source_hash=identity.get("source_hash"), data_hash=identity.get("data_hash"),
                        random_start_hash=tensor_content_hash(random_start), chart="head_r1",
                        init_epochs=epochs, channels=list(self.channels), output_dim=model.output_dim,
                        archive_rank=rank, compression_backend=backend, settings=settings, seeds=seeds,
                        pilot_epsilons=sorted(set((*PILOT_EPSILONS, epsilon))) if measure else [])
        asset_hash = content_hash(metadata)
        treatment_key = getattr(self, "treatment_key", f"{arm}-{content_hash(treatment)[:14]}")
        unit = f"assets-{base_family}-{partition}-{replica:04d}-{treatment_key}-{asset_hash[:16]}"
        completed = store.is_complete(unit)
        if completed:
            if read_json(store.unit_path(unit) / "manifest.json")["metadata"] != metadata:
                raise ValueError("completed fitted asset metadata changed")
        else:
            store.begin(unit, metadata)
        state = store.load_checkpoint(unit)
        if state is not None:
            if state.get("asset_hash") != asset_hash or state.get("plan_hash") != plan_hash:
                raise ValueError("fitted asset checkpoint identity changed")
            layout.assert_metadata(state["layout"])
        if completed:
            if state is None or state["stage"] != "ready":
                raise ValueError("completed fitted asset has no ready checkpoint")
            return unit, state, data, model, layout

        new_asset = state is None
        if new_asset:
            store.write_json(unit, "plan.json", plan)
            store.write_json(unit, "pairing.json", dict(seeds=seeds, **settings,
                matching=data["matched_bank"].rows.tolist(), schedule_hash=schedule_hash,
                support_replacements=list(schedule.replacements)))
            state = dict(stage="pretrain", epoch=0, offset=0, aux_cursor=0, optimizer=None,
                         theta=random_start, layout=layout.metadata(), asset_hash=asset_hash, plan_hash=plan_hash,
                         init_seconds=shared["seconds"] + schedule_seconds, pretrain_seconds=0., reference_seconds=0.,
                         stream_preparation_seconds=shared["stream_seconds"],
                         shared_preparation_seconds=shared["seconds"], crossing_seconds=shared["crossing_seconds"],
                         schedule_seconds=schedule_seconds, auxiliary_seconds=0., auxiliary_steps=0,
                         pilot_seconds=0., pilot_samples=[], gradient_samples=[], epoch_history=[],
                         epoch_nll_sum=0.)

        def checkpoint():
            nonlocal session_started
            now = time.perf_counter()
            state["init_seconds"] += now - session_started
            session_started = now
            store.save_checkpoint(unit, state)

        if new_asset:
            checkpoint()
        if state["stage"] == "pretrain":
            self._elfving_fit(unit, state, model, layout, ltm, stm, data, schedule,
                              metadata, checkpoint, batches, total)
        if state["stage"] == "reference":
            self._elfving_reference(unit, state, model, layout, ltm, nominal, seeds, backend, checkpoint)
        if state["stage"] != "ready":
            raise ValueError("unknown Plan 21 fitted asset stage")
        health = self._elfving_health(state, metadata, nominal, schedule)
        health["init_seconds"] += time.perf_counter() - session_started
        health["diagnostics"]["init_seconds"] = health["init_seconds"]
        store.write_json(unit, "health.json", health)
        store.complete(unit)
        return unit, state, data, model, layout

    def _elfving_fit(self, unit, state, model, layout, ltm, stm, data, schedule, meta, checkpoint, batches, total):
        cfg = self.cfg
        arm, strength, epsilon, cadence = (meta[k] for k in ("arm", "strength", "epsilon", "cadence"))
        floor = meta["settings"]["variance_floor"]
        theta = state["theta"].to(cfg.device).detach().requires_grad_()
        optimizer = torch.optim.Adam([theta], lr=cfg.init_learning_rate)
        if state["optimizer"] is not None:
            optimizer.load_state_dict(state["optimizer"])
        stm = stm.to(theta.device)
        indices = torch.tensor([i for spec in layout.specs if spec.name.startswith("features.")
                                for i in range(spec.start, spec.stop)], device=theta.device)
        monitors = {0, total // 2, total - 1}
        active_monitors = {0, (total // 2 // cadence) * cadence, ((total - 1) // cadence) * cadence}
        for epoch in range(state["epoch"], self.init_epochs):
            generator = torch.Generator().manual_seed(data["plan"]["seeds"]["epochs"][epoch])
            order = torch.randperm(cfg.init_size, generator=generator)
            for start in range(state["offset"], cfg.init_size, cfg.init_batch):
                self.check()
                started = time.perf_counter()
                step = epoch * batches + start // cfg.init_batch
                slot = step // cadence
                active_slot = step % cadence == 0
                if state["aux_cursor"] != slot + (not active_slot):
                    raise ValueError("initialization checkpoint auxiliary cursor is inconsistent")
                ids = order[start:start + cfg.init_batch]
                optimizer.zero_grad(set_to_none=True)
                normalized = flat_prediction(model, layout, theta, data["pretrain_x"][ids].to(theta))
                task_loss = gaussian_nll(normalized, data["pretrain_y"][ids].to(theta)).mean()
                loss = task_loss
                if meta["measure_ratios"] and step in monitors:
                    tick = time.perf_counter()
                    support, horizontal, vertical, targets, gaps, oracle = _auxiliary_inputs(
                        model, layout, theta, data, schedule.supports[slot], schedule.queries[slot], "pilot")
                    result = pilot_batch(theta, indices, task_loss, support, horizontal, vertical, targets,
                                         gaps, oracle, epsilons=meta["pilot_epsilons"], variance_floor=floor,
                                         check=self.check)
                    state["pilot_samples"].append(dict(step=step, epoch=epoch, offset=start, visit=slot,
                                                       by_epsilon=result))
                    state["pilot_seconds"] += time.perf_counter() - tick
                    del support, horizontal, vertical, targets, gaps, oracle
                if active_slot and arm != "A" and strength > 0:
                    synchronize(theta.device)
                    tick = time.perf_counter()
                    support, horizontal, vertical, _, gaps, oracle = _auxiliary_inputs(
                        model, layout, theta, data, schedule.supports[slot], schedule.queries[slot], arm)
                    pair = horizontal if arm in "DE" else vertical if arm in "FG" else (None, None)
                    aux = penalty(arm, support, *pair, gaps, epsilon=epsilon, variance_floor=floor, target=oracle)
                    synchronize(theta.device)
                    state["auxiliary_seconds"] += time.perf_counter() - tick
                    if not bool(aux.detach().isfinite()):
                        raise ValueError("nonfinite initialization penalty")
                    if step in active_monitors:
                        task_grad, = torch.autograd.grad(task_loss, theta, retain_graph=True)
                        aux_grad, = torch.autograd.grad(aux, theta, retain_graph=True)
                        sample = gradient_check(task_grad, aux_grad, indices)
                        sample.update(step=step, penalty=float(aux.detach()),
                                      realized_ratio=(strength * sample["ratio"]
                                                      if sample["ratio"] is not None else None))
                        state["gradient_samples"].append(finite_json(sample))
                    loss = task_loss + strength * aux
                    state["auxiliary_steps"] += 1
                loss.backward()
                theta.grad[stm] = 0
                optimizer.step()
                if not bool(torch.isfinite(theta).all()):
                    raise ValueError("nonfinite registration initialization")
                state["epoch_nll_sum"] += len(ids) * float(task_loss.detach())
                synchronize(cfg.device)
                state["pretrain_seconds"] += time.perf_counter() - started
                state["aux_cursor"] += int(active_slot)
                state["offset"] = start + len(ids)
                if state["offset"] == cfg.init_size:
                    record = dict(epoch=epoch + 1, train_nll=state["epoch_nll_sum"] / cfg.init_size)
                    if epoch + 1 in (15, 30, 45) and epoch + 1 < self.init_epochs:
                        val_mean = predict(model, layout, theta, data["validation_x"], cfg.evaluation_chunk, self.check)
                        record["validation_nll"] = float(gaussian_nll(val_mean, data["validation_y"]).mean())
                    state["epoch_history"].append(record)
                    state.update(epoch=epoch + 1, offset=0, epoch_nll_sum=0.)
                if (start // cfg.init_batch + 1) % 16 == 0 or state["offset"] == 0:
                    state.update(theta=cpu_tree(theta), optimizer=cpu_tree(optimizer.state_dict()))
                    checkpoint()
                    self.on_progress(stage="initialization", current=unit)
                    if getattr(self, "stop_at", None) == "pretrain":
                        raise StopRequested("acceptance stop after pretraining checkpoint")
        state.update(theta=cpu_tree(theta), training_optimizer=cpu_tree(optimizer.state_dict()), optimizer=None,
                     stage="reference", reference_offset=0,
                     fisher_sum=torch.zeros((len(ltm), len(ltm)), dtype=torch.float64))
        checkpoint()

    def _elfving_reference(self, unit, state, model, layout, ltm, nominal, seeds, backend, checkpoint):
        cfg = self.cfg
        theta = state["theta"].to(cfg.device)
        half = cfg.reference_size // 2
        while state["reference_offset"] < state.get("reference_target", cfg.reference_max_size):
            self.check()
            tick = time.perf_counter()
            start = state["reference_offset"]
            stop = min(start + cfg.fisher_chunk, *(end for end in (half, cfg.reference_size,
                                                                  cfg.reference_max_size) if end > start))
            inputs = nominal["reference_x"][start:stop].to(theta)
            matrix = reference_fisher(model, layout, theta, inputs, indices=ltm,
                                      chunk_size=cfg.fisher_chunk, check_stop=self.check)
            state["fisher_sum"] += len(inputs) * matrix.detach().cpu().double()
            state["reference_offset"] = stop
            if stop == half:
                state.update(prefix_sum=state["fisher_sum"].clone(), prefix_count=half)
            if stop == cfg.reference_size:
                disagreement = _nested_disagreement(state, state["fisher_sum"] / stop)
                state["reference_initial_disagreement"] = disagreement
                extend = disagreement is not None and disagreement > .1 and stop < cfg.reference_max_size
                state["reference_target"] = cfg.reference_max_size if extend else stop
                if extend:
                    state.update(prefix_sum=state["fisher_sum"].clone(), prefix_count=stop)
            synchronize(cfg.device)
            state["reference_seconds"] += time.perf_counter() - tick
            checkpoint()
            self.on_progress(stage="initial_fisher", current=unit)
            if getattr(self, "stop_at", None) in ("reference", "initial_fisher"):
                raise StopRequested("acceptance stop after initial Fisher checkpoint")
        full = state["fisher_sum"] / state["reference_offset"]
        state["reference_fisher"] = full
        tick = time.perf_counter()
        learner = initial_state(theta, ltm, full, capacity=cfg.reference_capacity, rank=self.archive_rank,
                                seed=seeds["initial_compression"], backend=backend, check_stop=self.check)
        state["learner"] = learner
        synchronize(cfg.device)
        state["compression_seconds"] = time.perf_counter() - tick
        state["fisher_health"] = dict(samples=state["reference_offset"], trace=float(full.trace()),
            initial_nested_relative_frobenius=state["reference_initial_disagreement"],
            nested_relative_frobenius=_nested_disagreement(state, full),
            target_integration="exact fixed-variance Gaussian", archive=learner["archive_diagnostics"])
        state["initial_panel_metrics"] = {domain: panel_metrics(model, layout, theta, panel, cfg, self.check)
                                          for domain, panel in nominal["panels"].items()}
        val_mean = predict(model, layout, theta, nominal["validation_x"], cfg.evaluation_chunk, self.check)
        target = nominal["validation_y"].double()
        squared = (val_mean.double() - target).square()
        val_error = squared.sum(-1) / 27
        val_cells = squared.reshape(-1, 9, 6).sum(-1) / 3
        zero_cells = target.square().reshape(-1, 9, 6).sum(-1) / 3
        centered = val_mean.double() - val_mean.double().mean(0)
        labels = torch.tensor(nominal["plan"]["validation_labels"])
        head = layout.unflatten_named(theta)["classifier.weight"].detach().double()
        state["initialization_validation"] = dict(mse=float(val_error.mean()),
            nll=float(gaussian_nll(val_mean.double(), target).mean()),
            zero_predictor_mse=float(zero_cells.mean()), per_cell_mse=val_cells.mean(0).tolist(),
            per_cell_zero_mse=zero_cells.mean(0).tolist(), count=len(val_error),
            prediction_covariance=(centered.T @ centered / max(1, len(centered) - 1)).tolist(),
            head_singular_values=torch.linalg.svdvals(head).cpu().tolist(),
            per_digit_mse={str(digit): float(val_cells[labels == digit].mean())
                           for digit in range(10) if (labels == digit).any()})
        state["epoch_history"][-1]["validation_nll"] = state["initialization_validation"]["nll"]
        for key in ("fisher_sum", "prefix_sum", "prefix_count"):
            state.pop(key, None)
        state["stage"] = "ready"
        checkpoint()

    @staticmethod
    def _elfving_health(state, meta, nominal, schedule):
        pilot = summarize_pilot(state["pilot_samples"], meta["pilot_epsilons"]) if meta["measure_ratios"] else None
        n = len(nominal["pretrain_x"])
        count = state["auxiliary_steps"]
        diagnostics = dict(auxiliary_seconds=state["auxiliary_seconds"], auxiliary_steps=count,
            auxiliary_timing_scope="support/query preparation, encoder forward and penalty solve; excludes backward",
            pilot_seconds=state["pilot_seconds"], shared_preparation_seconds=state["shared_preparation_seconds"],
            crossing_seconds=state["crossing_seconds"], schedule_seconds=state["schedule_seconds"],
            compression_seconds=state["compression_seconds"], gradient_samples=state["gradient_samples"],
            epochs=state["epoch_history"], support_replacements=len(schedule.replacements),
            distinct_source_images=9 * n, distinct_transformation_sets=n, original_renderings=n,
            crossed_renderings=n, matched_rectangles=n // 2,
            optimizer_exposures=n * state["epoch"], scheduled_visits=state["aux_cursor"],
            training_pair_visits=(count * 2 * meta["settings"]["query_rectangles"] if meta["arm"] in "DEFG" else 0))
        return finite_json({**{key: state[key] for key in ("initialization_validation", "initial_panel_metrics",
                            "init_seconds", "pretrain_seconds", "reference_seconds")},
                    "fisher": state["fisher_health"], "pilot": pilot, "diagnostics": diagnostics,
                    "gradient_ratios": pilot["by_epsilon"][f"{meta['epsilon']:g}"]["gradient_ratios"] if pilot else None})


def _nested_disagreement(state, full):
    if "prefix_sum" not in state:
        return None
    prefix = state["prefix_sum"] / state["prefix_count"]
    return float((full - prefix).norm() / full.norm().clamp_min(1e-30))
