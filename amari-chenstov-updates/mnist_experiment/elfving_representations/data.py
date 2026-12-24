"""Fixed training rectangles and a balanced, rank-checked support schedule."""

from dataclasses import dataclass

import torch
from torch import Tensor

from mnist_experiment.fisher_memory_grid_registration.data import (
    TRANSFORM_CHUNK, affine_from_parameters, render_pairs,
)
from src.seeding import derive_component_seed


TARGET_RANK_RTOL = 1e-10
SUPPORT_RESERVE = 8


@dataclass(frozen=True)
class MatchedBank:
    rows: Tensor
    crossed: Tensor  # Indexed by geometry row; handwriting is its matched partner.

    def corners(self, original: Tensor, rectangles: Tensor) -> Tensor:
        """Return rectangles in row-major order: ii, ij, ji, jj."""
        i, j = self.rows[rectangles].unbind(1)
        return torch.stack((original[i], self.crossed[i], self.crossed[j], original[j]), dim=1)

    def gaps(self, targets: Tensor, rectangles: Tensor) -> Tensor:
        i, j = self.rows[rectangles].unbind(1)
        return (targets[i].double() - targets[j].double()).repeat_interleave(2, dim=0)


def matched_bank(source, source_ids, transforms, seed, check=lambda: None):
    ids = torch.as_tensor(source_ids, dtype=torch.long)
    transforms = torch.as_tensor(transforms, dtype=torch.float64)
    n = len(ids)
    if (ids.shape != (n, 9) or transforms.shape != (n, 9, 6) or not n or n % 2
            or ids.unique().numel() != ids.numel()):
        raise ValueError("rectangles require an even bank of disjoint nine-cell source rows")
    rows = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).reshape(-1, 2)
    partner = torch.empty(n, dtype=torch.long)
    partner[rows] = rows.flip(1)
    matrix, translation = affine_from_parameters(transforms)
    crossed = torch.empty(n, 2, 84, 84, dtype=torch.float32)
    for start in range(0, n, TRANSFORM_CHUNK):
        check()
        stop = min(n, start + TRANSFORM_CHUNK)
        selected = ids[partner[start:stop]].flatten().tolist()
        raw = source.images(selected, test=False).to(device="cpu", dtype=torch.float32)
        crossed[start:stop] = render_pairs(raw.reshape(-1, 9, 1, 28, 28),
                                           matrix[start:stop], translation[start:stop], check)
    return MatchedBank(rows, crossed)


@dataclass(frozen=True)
class AuxiliarySchedule:
    supports: Tensor
    queries: Tensor
    replacements: tuple[dict, ...]


def auxiliary_schedule(rows, targets, support_size, query_rectangles, steps, *, query_seed,
                       support_seed, reserve_seed, check=lambda: None):
    """Use a cyclic query permutation and prioritize eligible rows with fewer visits."""
    n, width = targets.shape
    if (len(rows) * 2 != n or steps < 1 or not 1 <= query_rectangles <= len(rows)
            or not width < support_size <= n - 2 * query_rectangles):
        raise ValueError("auxiliary support must allow full centered target rank outside query rows")
    target = targets.double()
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite training targets")
    q_order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(query_seed))
    priorities = torch.Generator().manual_seed(support_seed)
    q_range = torch.arange(query_rectangles)
    visits = torch.zeros(n, dtype=torch.long)
    replacements = []
    supports = torch.empty(steps, support_size, dtype=torch.long)
    queries = torch.empty(steps, query_rectangles, dtype=torch.long)
    for step in range(steps):
        check()
        query = q_order[(step * query_rectangles + q_range) % len(rows)]
        unavailable = rows[query].flatten()
        for attempt in range(SUPPORT_RESERVE + 1):
            generator = (priorities if not attempt else torch.Generator().manual_seed(
                derive_component_seed(reserve_seed, f"{step}:{attempt}")))
            permutation = torch.randperm(n, generator=generator)
            priority = visits * n + permutation
            if attempt:
                # The reserve may move out of the least-visited subset to restore rank.
                priority = permutation
            priority[unavailable] = torch.iinfo(torch.long).max
            support = torch.topk(priority, support_size, largest=False, sorted=True).indices
            y = target[support]
            singular = torch.linalg.svdvals(y - y.mean(0))
            rank = int((singular > TARGET_RANK_RTOL * singular[0]).sum())
            if rank == width:
                break
            replacements.append(dict(step=step, attempt=attempt, rank=rank,
                                     cause="deficient_centered_targets"))
        else:
            raise ValueError(f"auxiliary support at visit {step} remains rank deficient; enlarge support")
        visits[support] += 1
        supports[step], queries[step] = support, query
    return AuxiliarySchedule(supports, queries, tuple(replacements))
