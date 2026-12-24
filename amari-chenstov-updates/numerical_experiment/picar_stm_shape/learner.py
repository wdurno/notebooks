"""Variable-STM fits with loss-gradient diagnostics and the repaired archive.

H1 keeps the historical fit arithmetic and numerical RNG draw order. Separate
diagnostic autograd calls neither enter the optimizer nor consume randomness.
FD-off still consumes the old FD draws for matched H1/source RNG equivalence,
but never evaluates KL. Empty STM (R) bypasses FD draws and KL entirely.
"""

import copy
import math
import time
from dataclasses import asdict

import torch

from numerical_experiment.picar_head_awac.learner import Learner as OriginalLearner, Recipe
from numerical_experiment.picar_head_awac.likelihood import data_loss, joint_kl
from numerical_experiment.picar_alignment_coverage.archive import Archive
from numerical_experiment.picar_solver_repair.numerics import adaptive_metric


def gradient_diagnostics(data_gradient, fd_gradient, ltm, stm, *, threshold=1e-12):
    """Norms of live NLL+disagreement and lambda-weighted FD loss gradients.

    A small/absent denominator is missing information, not a large ratio.
    These are loss gradients g=-s, not new observations or Fisher factors.
    """
    result = {}
    for bank, indices in (("ltm", ltm), ("stm", stm)):
        data_norm = float(data_gradient[indices].norm())
        fd_norm = float(fd_gradient[indices].norm())
        informative = data_norm > threshold
        result.update({f"data_gradient_{bank}_norm": data_norm,
                       f"fd_gradient_{bank}_norm": fd_norm,
                       f"fd_data_{bank}_ratio": fd_norm/data_norm if informative else None,
                       f"data_gradient_{bank}_near_zero": not informative})
    return result


class Learner(OriginalLearner):
    def __init__(self, heads, recipe, seed, method="td_fd"):
        super().__init__(heads, recipe, seed, method)
        if not math.isfinite(recipe.fd_strength) or recipe.fd_strength < 0:
            raise ValueError("fd_strength must be finite and nonnegative")
        if not len(self.stm) and recipe.fd_strength != 0:
            raise ValueError("R requires fd_strength=0")
        self.archive = Archive.from_state_dict(self.archive.state_dict(), device=self.device,
                                               dtype=self.vector.dtype)

    def state_dict(self):
        return {**super().state_dict(), "schema": 2,
                "shape": self.heads.shape, "inventory": self.coordinates.inventory(),
                "buffers": {n: b.detach().cpu().clone() for n, b in self.heads.named_buffers()}}

    def load_state_dict(self, state):
        if state.get("schema") not in (1, 2):
            raise ValueError("unsupported learner state schema")
        if state["recipe"] != asdict(self.recipe) or state["method"] != self.method:
            raise ValueError("learner resume identity differs")
        if state.get("shape", "H1") != self.heads.shape:
            raise ValueError("learner STM shape differs")
        if state.get("inventory", self.coordinates.inventory()) != self.coordinates.inventory():
            raise ValueError("learner named parameter inventory differs")
        expected = {"vector": self.vector.shape, "target": self.vector.shape,
                    "moment": self.vector.shape, "anchor": (len(self.ltm),)}
        values = {}
        for key, shape in expected.items():
            value = state[key]
            if value.shape != shape or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"invalid checkpoint {key}")
            values[key] = value.to(device=self.device, dtype=self.vector.dtype).clone()
        if bool((values["moment"] < 0).any()):
            raise ValueError("negative optimizer second moment")
        archive = Archive.from_state_dict(state["archive"], device=self.device, dtype=self.vector.dtype)
        if archive.diagonal.shape != (len(self.ltm),) or archive.rank != self.recipe.rank:
            raise ValueError("learner archive coordinate/rank mismatch")
        buffers = dict(self.heads.named_buffers())
        saved_buffers = state.get("buffers", buffers)
        if buffers.keys() != saved_buffers.keys() or any(
                saved_buffers[n].shape != b.shape or not torch.isfinite(saved_buffers[n]).all()
                or bool((saved_buffers[n] <= 0).any()) for n, b in buffers.items()):
            raise ValueError("invalid checkpoint adapter scales")
        counters = {k: state[k] for k in ("evaluations", "version", "retired")}
        if any(type(v) is not int or v < 0 for v in counters.values()):
            raise ValueError("invalid learner counters")
        if state["rng"].keys() != self.generators.keys():
            raise ValueError("learner named RNG streams differ")
        generators = {}
        for name, value in state["rng"].items():
            generator = torch.Generator(device=self.device)
            generator.set_state(value.cpu())
            generators[name] = generator
        self.__dict__.update(values, archive=archive, generators=generators, **counters)
        with torch.no_grad():
            for name, buffer in buffers.items():
                buffer.copy_(saved_buffers[name])
        self.coordinates.publish(self.vector)

    def fit(self, records, acquired, check=lambda: None):
        rollback = copy.deepcopy(self.state_dict())
        tick = time.monotonic()
        try:
            cfg = self.recipe
            data, design, diagnostic = self.design(records)
            center = self.vector.clone()
            vector = center.clone().requires_grad_()
            moments = self.moment.clone()
            ages = torch.tensor([min(1., max(0., (acquired-r["arrival"]-1)/cfg.capacity))
                                 for r in records], device=self.device)
            draws, probe = None, torch.zeros_like(vector)
            if len(self.stm):
                draws = torch.randn((len(records), cfg.integration_draws, 7),
                                    generator=self.generators["fd"], device=self.device)
                probe[self.stm] = (2*torch.randint(2, (len(self.stm),), generator=self.generators["fd"],
                                                 device=self.device)-1).to(vector.dtype)
            omega = (1-cfg.pi)/cfg.pi
            ridge = omega*cfg.ridge*self.archive.diagonal.mean().clamp_min(1e-12)
            rows = []
            for j in range(cfg.steps):
                output = self.coordinates.predict(vector, data["feature"], data["action"])
                parts = data_loss(output, data["action"], design)
                nll = parts["nll"].mean()
                live = nll + parts["disagreement"].mean()
                data_gradient = torch.autograd.grad(live, vector, retain_graph=True)[0].detach()
                fd, unweighted = vector.new_zeros(()), vector.new_zeros(())
                fd_gradient = torch.zeros_like(vector)
                if cfg.fd_strength > 0 and len(self.stm):
                    shift = cfg.fd_step * .5 * probe
                    kl = .5*(joint_kl(self.coordinates, vector+shift, vector-shift, data["feature"], design, draws)
                             + joint_kl(self.coordinates, vector-shift, vector+shift, data["feature"], design, draws))
                    fd = (ages.square()*kl).mean()/(cfg.fd_step**2*len(self.stm))
                    unweighted = kl.mean()/(cfg.fd_step**2*len(self.stm))
                    fd_gradient = torch.autograd.grad(cfg.fd_strength*fd, vector, retain_graph=True)[0].detach()
                    live = live + cfg.fd_strength*fd
                gradient = torch.autograd.grad(live, vector)[0].detach()
                if not all(torch.isfinite(g).all() for g in (gradient, data_gradient, fd_gradient)):
                    raise FloatingPointError("nonfinite head gradient")
                metric, moments = adaptive_metric(gradient, moments, self.evaluations+j+1, cfg.learning_rate)
                offset = vector.detach()-center
                force = gradient + ridge*offset
                force[self.ltm] += omega*self.archive.matvec(vector.detach()[self.ltm]-self.anchor)
                displacement = -force/(metric+ridge)
                displacement[self.ltm] = -self.archive.solve(force[self.ltm], metric[self.ltm]+ridge, weight=omega)
                free_force = gradient[self.ltm]+ridge*offset[self.ltm]
                free = -free_force/(metric[self.ltm]+ridge)
                ewc = .5*omega*self.archive.quadratic(vector.detach()[self.ltm]-self.anchor)
                rows.append({"data_nll": float(nll.detach()), "fd": float((cfg.fd_strength*fd).detach()),
                    "actor_nll": float(parts["actor"].detach().mean()),
                    "critic_nll": float(parts["critic"].detach().mean()),
                    "critic_disagreement": float(parts["disagreement"].detach().mean()),
                    "td_residual_rmse": float((((output["q1"].detach()+output["q2"].detach())/2
                                                 - design.targets).square().mean()).sqrt()),
                    "target_mean": float(design.targets.mean()),
                    "ewc": float(ewc), "gradient_norm": float(gradient.norm()),
                    "ewc_proposal_difference": float((displacement[self.ltm]-free).norm()),
                    "step_norm": float(displacement.norm()),
                    "fd_strength": cfg.fd_strength, "stm_dimension": len(self.stm),
                    "fd_unit_weighted": float(fd.detach()), "fd_unit_unweighted": float(unweighted.detach()),
                    "fd_unweighted": float((cfg.fd_strength*unweighted).detach()),
                    "step_ltm_norm": float(displacement[self.ltm].norm()),
                    "step_stm_norm": float(displacement[self.stm].norm()),
                    **gradient_diagnostics(data_gradient, fd_gradient, self.ltm, self.stm)})
                vector = (vector.detach()+displacement).requires_grad_()
                check()
            if not torch.isfinite(vector).all():
                raise FloatingPointError("nonfinite head proposal")
            self.vector, self.moment = vector.detach(), moments.detach()
            self.anchor = self.vector[self.ltm].clone()
            self.target.lerp_(self.vector, cfg.target_rate)
            self.coordinates.publish(self.vector)
            self.evaluations += cfg.steps
            self.version += 1
            return {**rows[0], **diagnostic, "inner": rows, "n": acquired,
                "update_seconds": time.monotonic()-tick, "replay_count": len(records),
                "age_mean": float(ages.mean()), "age_saturated": float((ages >= 1).float().mean()),
                "optimizer_exposures": len(records)*cfg.steps,
                "post_step_ewc": float(.5*omega*self.archive.quadratic(self.vector[self.ltm]-center[self.ltm]))}
        except BaseException:
            self.load_state_dict(rollback)
            raise
