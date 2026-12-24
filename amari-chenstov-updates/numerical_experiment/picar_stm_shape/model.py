"""Fix11 STM shapes in the unchanged dense-LTM chart.

``Heads(shape, seed)`` defaults to S128/critic-width12. H1 is constructed by
the historical producer, including its rank-one initialization and scale=1.
Other shapes keep those rank-one A factors; rank two appends independently
module/bank-seeded rows to A and zero columns to B. There is no rank scaling.
"""

import copy
from dataclasses import asdict, is_dataclass

import torch
from torch import nn

from src.seeding import derive_component_seed
from numerical_experiment.picar.models import LowRankBank
from numerical_experiment.picar_head_awac.model import (
    Coordinates, FrozenFeatures, Heads as OriginalHeads,
)


SHAPES = ("R", "A1", "A2", "H1", "H2")
STM_COUNTS = {"R": 0, "A1": 135, "A2": 270, "H1": 455, "H2": 884}
MODULES = ("actor", "q1.0", "q1.2", "q2.0", "q2.2")


class DenseLinear(nn.Module):
    """A dense map retaining the historical ``.ltm`` names, without a bank."""

    def __init__(self, ltm):
        super().__init__()
        self.ltm = ltm

    def forward(self, x):
        return self.ltm(x)

    def effective_weight(self):
        return self.ltm.weight


def _rank(shape, name):
    if shape == "R" or (shape.startswith("A") and name != "actor"):
        return 0
    return 2 if shape.endswith("2") and not name.endswith(".2") else 1


def _appended_a(seed, name, columns, count, reference):
    generator = torch.Generator().manual_seed(
        derive_component_seed(seed, "fix11:" + name + ":stm:A:append"))
    values = torch.empty(count, columns, dtype=reference.dtype, device="cpu")
    nn.init.kaiming_uniform_(values, a=5**.5, generator=generator)
    return values.to(reference.device)


class Heads(OriginalHeads):
    def __init__(self, shape="H1", seed=199001, *, hidden=128, width=12):
        if shape not in SHAPES:
            raise ValueError(f"unknown STM shape: {shape}")
        super().__init__(hidden=hidden, width=width, seed=seed)
        self.shape = shape
        for name in MODULES:
            module = self.get_submodule(name)
            rank = _rank(shape, name)
            if not rank:
                parent, _, leaf = name.rpartition(".")
                setattr(self.get_submodule(parent), leaf, DenseLinear(module.ltm))
            elif rank > 1:
                # Isolate constructor randomness as well as the appended A rows.
                with torch.random.fork_rng(devices=[]):
                    bank = LowRankBank(module.ltm.in_features, module.ltm.out_features,
                                       rank, generator=torch.Generator().manual_seed(0))
                with torch.no_grad():
                    bank.A[:1].copy_(module.stm.A)
                    bank.A[1:].copy_(_appended_a(seed, name, bank.A.shape[1], rank-1, bank.A))
                    bank.scale.copy_(module.stm.scale)
                module.stm = bank
        if hidden == 128 and width == 12:
            counts = {bank: len(rows) for bank, rows in Coordinates(self).indices.items()}
            if counts != {"ltm": 4193, "stm": STM_COUNTS[shape]}:
                raise RuntimeError(f"unexpected Fix11 parameter inventory: {counts}")


def _state_parameters(coordinates, vector):
    if vector.ndim != 1 or vector.numel() != sum(coordinates.sizes.values()):
        raise ValueError("checkpoint vector does not match named source coordinates")
    if not vector.is_floating_point() or not torch.isfinite(vector).all():
        raise ValueError("nonfinite checkpoint vector")
    return coordinates.parameters(vector.detach().cpu())


def remap_initial(source_state, source_heads, target_heads, recipe, seed):
    """Return a loadable initial state, mapping all optimizer vectors by name.

    This is an initialization migration, not a way to truncate a trained STM:
    source vector/target B must be zero. LTM/target/moment, anchor, archive and
    counters are preserved. Shared STM coordinates/moments are copied, new A
    rows are module-seeded, new B/moments are zero. Source RNG is copied here;
    ``numerics.create_learner`` replaces it with fresh trajectory generators.
    Inputs (including the heads) are not mutated. No Fisher recomputation.
    """
    source, target = Coordinates(source_heads), Coordinates(target_heads)
    source_ltm = [(n, source.shapes[n]) for n in source.names if ".ltm." in n]
    target_ltm = [(n, target.shapes[n]) for n in target.names if ".ltm." in n]
    if source_ltm != target_ltm:
        raise ValueError("LTM names, shapes or archive coordinate order differ")
    if source_state.get("inventory", source.inventory()) != source.inventory():
        raise ValueError("source checkpoint parameter inventory differs")
    resolved = asdict(recipe) if is_dataclass(recipe) else dict(recipe)
    if not len(target.indices["stm"]) and resolved["fd_strength"] != 0:
        raise ValueError("R requires fd_strength=0")
    if source_state["archive"]["rank"] != resolved["rank"]:
        raise ValueError("initial archive rank must not change during remapping")
    size = len(source.indices["ltm"])
    if (source_state["anchor"].shape != (size,)
            or source_state["archive"]["diagonal"].shape != (size,)
            or source_state["archive"]["factor"].shape[0] != size):
        raise ValueError("initial anchor/archive LTM coordinates differ")
    mapped = copy.deepcopy(source_state)
    for key in ("vector", "target", "moment"):
        old = _state_parameters(source, source_state[key])
        values = []
        for name in source.names:
            if key != "moment" and name.endswith(".stm.B") and bool(old[name].count_nonzero()):
                raise ValueError("initial remap requires neutral source STM vector and target")
        for name in target.names:
            shape = target.shapes[name]
            value = source_state[key].new_zeros(shape, device="cpu")
            if ".ltm." in name:
                value.copy_(old[name])
            elif name in old:
                original = old[name]
                if original.ndim != 2 or original.shape[0 if name.endswith(".A") else 1] > shape[0 if name.endswith(".A") else 1]:
                    raise ValueError("initial remap cannot truncate STM rank")
                if name.endswith(".A"):
                    if original.shape[1] != shape[1]:
                        raise ValueError("STM input shape differs")
                    count = original.shape[0]
                    value[:count].copy_(original)
                    if key != "moment" and count < shape[0]:
                        value[count:].copy_(_appended_a(seed, name[:-6], shape[1], shape[0]-count, value))
                else:
                    if original.shape[0] != shape[0]:
                        raise ValueError("STM output shape differs")
                    value[:, :original.shape[1]].copy_(original)
            else:
                raise ValueError(f"source initial bank is missing: {name}")
            values.append(value.flatten())
        mapped[key] = torch.cat(values)
    buffers = {n: b.detach().cpu().clone() for n, b in target_heads.named_buffers()}
    old_buffers = source_state.get("buffers", dict(source_heads.named_buffers()))
    for name, value in buffers.items():
        if name not in old_buffers or old_buffers[name].shape != value.shape:
            raise ValueError(f"initial adapter scale is missing: {name}")
        buffers[name] = old_buffers[name].detach().cpu().clone()
    mapped.update(schema=2, recipe=resolved, shape=target_heads.shape,
                  inventory=target.inventory(), buffers=buffers)
    return mapped


def create_learner(source, shape, recipe, seed):
    """Campaign bootstrap API; see numerics.create_learner for state/RNG rules."""
    from .numerics import create_learner as create
    return create(source, shape, recipe, seed)
