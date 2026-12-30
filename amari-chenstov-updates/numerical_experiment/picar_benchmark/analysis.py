"""Plan 24 statistics on matched post-interference starts and owner histories.

Rates and margins are fractions, not percentage points. Inference and pilot
resampling assume independent histories conditional on the fixed foundation(s).
Shared training-world effects need a design that accounts for that dependence.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import ceil, expm1, isfinite, log, sqrt
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
from scipy.special import kl_div
from scipy.stats import beta, t as student_t


TASKS = {"distance": ("near", "far"), "passage": ("left", "right")}


class ArmScores(NamedTuple):
    challenger_short: float
    incumbent_full: float
    incumbent_short: float

    @property
    def d(self) -> float:
        return float(self.challenger_short) - float(self.incumbent_full)

    @property
    def g(self) -> float:
        return float(self.challenger_short) - float(self.incumbent_short)

    @property
    def incumbent_gain(self) -> float:
        return float(self.incumbent_full) - float(self.incumbent_short)


@dataclass(frozen=True)
class MatchedStart:
    """All three branches on one start, scored as clean correct completions.

    Incorrect choices, timeouts, collisions, rescues and prespecified unusable
    policies score zero, not missing. Unavailable evidence is not a zero.
    ``room_id`` is local to a block; omit it only for independent starts.
    """

    block_id: str
    task: str
    convention: str
    start_id: str
    scores: ArmScores
    room_id: str | None = None


@dataclass(frozen=True)
class TaskScores:
    convention: str
    starts: int
    means: ArmScores


@dataclass(frozen=True)
class BlockContrast:
    block_id: str
    distance: TaskScores
    passage: TaskScores

    @property
    def scores(self) -> ArmScores:
        return _arm_means([self.distance.means, self.passage.means])


def _arm_means(scores: Sequence[ArmScores]) -> ArmScores:
    return ArmScores(*np.mean(scores, axis=0).tolist())


def _group_starts(starts, expected_starts=None):
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in starts:
        key = (row.block_id, row.task, row.start_id)
        if key in seen:
            raise ValueError(f"duplicate matched start: {key}")
        if row.task not in TASKS or row.convention not in TASKS[row.task]:
            raise ValueError(f"invalid task or convention: {key}")
        if len(row.scores) != 3 or any(value not in (0, 1) for value in row.scores):
            raise ValueError(f"all three branch scores must be binary: {key}")
        groups[row.block_id][row.task].append(row)
        seen.add(key)
    if expected_starts is not None and seen != set(expected_starts):
        raise ValueError("matched starts differ from the expected roster")
    if not groups:
        raise ValueError("no matched starts")
    for block, tasks in groups.items():
        if tasks.keys() != TASKS.keys():
            raise ValueError(f"block {block} needs both primary tasks")
        for rows in tasks.values():
            if any(row.convention != rows[0].convention for row in rows):
                raise ValueError(f"mixed owner conventions in block {block}")
    return groups


def block_contrasts(
    starts: Iterable[MatchedStart], *,
    expected_starts: Iterable[tuple[str, str, str]] | None = None,
) -> tuple[BlockContrast, ...]:
    """Average within task first, then weight both tasks equally per owner.

    For a locked analysis supply the roster of (block_id, task, start_id)
    triples so entirely missing starts or histories cannot go unnoticed.
    """
    groups = _group_starts(starts, expected_starts)
    return tuple(
        BlockContrast(block, *(
            TaskScores(rows[0].convention, len(rows), _arm_means([r.scores for r in rows]))
            for rows in (tasks[task] for task in TASKS)
        ))
        for block, tasks in sorted(groups.items())
    )


@dataclass(frozen=True)
class ContrastSummary:
    blocks: int
    scores: ArmScores


def summarize_blocks(
    blocks: Sequence[BlockContrast],
) -> tuple[ContrastSummary, dict[tuple[str, str], ContrastSummary]]:
    """Raw arm means and contrasts overall, and for each task and convention."""
    if not blocks or len({block.block_id for block in blocks}) != len(blocks):
        raise ValueError("need nonempty, unique blocks")
    by_convention = defaultdict(list)
    for block in blocks:
        for task in TASKS:
            scores = getattr(block, task)
            by_convention[task, scores.convention].append(scores.means)
    return (
        ContrastSummary(len(blocks), _arm_means([block.scores for block in blocks])),
        {key: ContrastSummary(len(scores), _arm_means(scores))
         for key, scores in sorted(by_convention.items())},
    )


def _probability(value: float, name: str) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1")


def _lower_bounds(values: np.ndarray, alpha: float, method: str) -> np.ndarray:
    _probability(alpha, "alpha")
    n = values.shape[-1]
    if n < 2 or not np.all(np.isfinite(values) & (np.abs(values) <= 1)):
        raise ValueError("need at least two block differences in [-1, 1]")
    means = values.mean(axis=-1)
    if method == "hoeffding":
        return np.maximum(-1, means - sqrt(2 * log(1 / alpha) / n))
    if method != "t":
        raise ValueError(f"unknown lower bound method: {method}")
    se = values.std(axis=-1, ddof=1) / sqrt(n)
    # A degenerate t statistic does not demonstrate a population effect.
    return np.where(np.ptp(values, axis=-1) > 0, means - student_t.isf(alpha, n - 1) * se,
                    np.nan)


@dataclass(frozen=True)
class LowerTest:
    estimate: float
    lower: float | None
    threshold: float

    @property
    def passed(self) -> bool:
        return self.lower is not None and self.lower > self.threshold


@dataclass(frozen=True)
class FixedSequence:
    practical_eligible: bool
    noninferiority: LowerTest | None
    benefit: LowerTest | None

    @property
    def passed(self) -> bool:
        return self.benefit is not None and self.benefit.passed


def fixed_sequence(
    blocks: Sequence[BlockContrast], *, practical_eligible: bool,
    margin: float = 0.05, alpha: float = 0.05, method: str = "t",
) -> FixedSequence:
    """Test D against -margin, then G against zero at the same one-sided alpha.

    A skipped test is None. An undefined t bound cannot pass. Choose and
    validate the bound on development data before using it for confirmation.
    """
    _probability(margin, "margin")
    if len({block.block_id for block in blocks}) != len(blocks):
        raise ValueError("duplicate inference block")
    if not practical_eligible:
        return FixedSequence(False, None, None)

    def test(values, threshold):
        values = np.asarray(values, dtype=float)
        lower = float(_lower_bounds(values, alpha, method))
        return LowerTest(float(values.mean()), lower if isfinite(lower) else None, threshold)

    pairs = [block.scores for block in blocks]
    d = test([pair.d for pair in pairs], -margin)
    g = test([pair.g for pair in pairs], 0) if d.passed else None
    return FixedSequence(True, d, g)


def rare_event_upper_bound(
    counts: Iterable[tuple[int, int]], *, alpha: float = 0.05, method: str = "bounded",
) -> float:
    """Upper confidence bound on the equally weighted mean history rate.

    Pass (events, eligible opportunities) per independent history. ``bounded``
    inverts the bounded-variable Chernoff bound (no iid requirement). ``any``
    uses exact binomial inference on histories with any event, a conservative
    bound for the mean rate when history indicators are iid. Neither assumes
    opportunities within a history are independent or pools their denominators.
    """
    _probability(alpha, "alpha")
    counts = tuple(counts)
    if not counts or any(
        not isinstance(k, (int, np.integer)) or not isinstance(n, (int, np.integer))
        or n <= 0 or not 0 <= k <= n for k, n in counts
    ):
        raise ValueError("need valid event counts with positive history denominators")
    n = len(counts)
    if method == "any":
        any_event = sum(k > 0 for k, _ in counts)
        return 1.0 if any_event == n else float(beta.isf(alpha, any_event + 1, n - any_event))
    if method != "bounded":
        raise ValueError(f"unknown rare-event bound method: {method}")
    rate = sum(k / trials for k, trials in counts) / n
    if rate == 0:
        return -expm1(log(alpha) / n)
    if rate == 1:
        return 1.0
    # For independent [0, 1] rates, P(mean <= x) <= exp(-n KL(x || E mean)).
    target = -log(alpha) / n
    lo, hi = rate, 1.0
    for _ in range(54):
        q = (lo + hi) / 2
        divergence = kl_div(rate, q) + kl_div(1 - rate, 1 - q)
        if divergence > target:
            hi = q
        else:
            lo = q
    return hi


def _room_panels(starts):
    """Group paired start differences by room and by its task composition."""
    for block, tasks in sorted(_group_starts(starts).items()):
        rooms = defaultdict(lambda: [[], []])
        for i, task in enumerate(TASKS):
            for row in tasks[task]:
                room = (row.room_id,) if row.room_id is not None else (task, row.start_id)
                rooms[room][i].append((row.scores.d, row.scores.g))
        strata = defaultdict(list)
        for room in sorted(rooms):
            rows = rooms[room]
            shape = tuple(map(len, rows))
            totals = [np.asarray(r).sum(axis=0) if r else np.zeros(2) for r in rows]
            strata[shape].append(totals)
        owner = tuple(tasks[task][0].convention for task in TASKS)
        yield block, owner, {key: np.asarray(strata[key]) for key in sorted(strata)}


@dataclass(frozen=True)
class VarianceComponents:
    blocks: int
    observed: float
    finite_test_noise: float
    between_history: float
    within_start: float


def estimate_variance(
    starts: Iterable[MatchedStart], *, contrast: str = "d",
) -> VarianceComponents:
    """Pilot method-of-moments decomposition for D or G.

    Room totals are sampled independently within fixed task-composition strata.
    Shared starts and cross-task room correlations stay paired. The between
    estimate is intentionally unclipped; owner stratification is considered in
    the design simulation, not subtracted from this marginal variance guide.
    """
    if contrast not in ("d", "g"):
        raise ValueError("contrast must be d or g")
    means, noise, within = [], [], []
    j = ("d", "g").index(contrast)
    for _, _, strata in _room_panels(starts):
        counts = np.sum([np.asarray(shape) * len(rooms) for shape, rooms in strata.items()],
                        axis=0)
        room_means = [(rooms[:, :, j] / (2 * counts)).sum(axis=1) for rooms in strata.values()]
        if any(len(rooms) < 2 for rooms in room_means):
            raise ValueError("need at least two rooms per block and room composition")
        means.append(sum(rooms.sum() for rooms in room_means))
        noise.append(sum(len(rooms) * rooms.var(ddof=1) for rooms in room_means))
        within.append(noise[-1] * counts.sum())
    if len(means) < 2:
        raise ValueError("need at least two pilot histories")
    observed = float(np.var(means, ddof=1))
    finite = float(np.mean(noise))
    return VarianceComponents(len(means), observed, finite, observed - finite,
                              float(np.mean(within)))


def optimal_starts(
    *, training_cost: float, start_cost: float, between_history: float, within_start: float,
) -> float | None:
    """Continuous total-start allocation guide, not a locked sample size.

    Use positive between-history sensitivity values when the pilot estimate
    is nonpositive. A None result calls for sensitivity or more pilot blocks.
    """
    if (not all(map(isfinite, (training_cost, start_cost, between_history, within_start)))
            or training_cost <= 0 or start_cost <= 0 or within_start < 0):
        raise ValueError("need positive costs and finite variance estimates")
    if between_history <= 0:
        return None
    return sqrt(training_cost * within_start / (start_cost * between_history))


def normal_block_count(
    sd: float, *, effect: float = 0.05, power: float = 0.90, alpha: float = 0.05,
) -> int:
    """Normal approximation, rounded up to an even owner-balanced count."""
    _probability(alpha, "alpha")
    if not (0 < sd <= 1 and 0 < effect <= 2 and alpha < power < 1):
        raise ValueError("invalid SD, effect, or target power")
    normal = NormalDist()
    n = ((normal.inv_cdf(1 - alpha) + normal.inv_cdf(power)) * sd / effect) ** 2
    return 2 * max(1, ceil(n / 2))


@dataclass(frozen=True)
class DesignDraws:
    contrasts: np.ndarray  # (repetitions, blocks, [D, G])
    block_ids: np.ndarray  # source pilot history for each draw


def resample_design(
    starts: Iterable[MatchedStart], *, blocks: int,
    rooms_per_composition: Mapping[tuple[int, int], int], repetitions: int, seed: int,
) -> DesignDraws:
    """Explore an allocation by resampling histories and their matched rooms.

    Each replicate balances both owner marginals exactly (all four settings as
    evenly as possible). A composition is (distance starts, passage starts)
    per room; an allocation fixes room draws per composition and equal task
    totals. All branches and both tasks in a drawn room travel together.

    Use high-quality panels or synthetic populations for calibration. With
    small pilot panels, resampling both levels can count pilot test noise twice;
    use this as sensitivity, not a power guarantee or a null-boundary generator.
    """
    if blocks < 2 or blocks % 2 or repetitions < 1:
        raise ValueError("need an even positive block count and positive repetitions")
    panels = tuple(_room_panels(starts))
    compositions = sorted(rooms_per_composition)
    if (not compositions or any(
        not isinstance(n, (int, np.integer)) or n < 1 for n in rooms_per_composition.values()
    ) or any(panel.keys() != rooms_per_composition.keys() for _, _, panel in panels)):
        raise ValueError("need positive room counts for the common pilot compositions")
    counts = np.sum([np.asarray(shape) * rooms_per_composition[shape]
                     for shape in compositions], axis=0)
    if counts[0] != counts[1] or counts[0] == 0:
        raise ValueError("room allocation must give equal starts for both tasks")
    settings = tuple(product(*TASKS.values()))
    sources = [[i for i, (_, owner, _) in enumerate(panels) if owner == setting]
               for setting in settings]
    if any(not ids for ids in sources):
        raise ValueError("pilot panels must cover all four owner settings")

    rng = np.random.default_rng(seed)
    slots = np.tile(np.repeat(np.arange(4), blocks // 4), (repetitions, 1))
    if blocks % 4:
        extra = rng.integers(2, size=repetitions)
        slots = np.column_stack([slots, extra, 3 - extra])
    chosen = np.empty_like(slots)
    for setting, ids in enumerate(sources):
        mask = slots == setting
        chosen[mask] = rng.choice(ids, size=mask.sum())

    contrasts = np.empty((repetitions, blocks, 2))
    for i, (_, _, strata) in enumerate(panels):
        mask = chosen == i
        totals = np.zeros((mask.sum(), 2, 2))
        for shape in compositions:
            rooms = strata[shape]
            indices = rng.integers(len(rooms), size=(len(totals), rooms_per_composition[shape]))
            totals += rooms[indices].sum(axis=1)
        contrasts[mask] = (totals / (2 * counts[:, None])).sum(axis=1)
    return DesignDraws(contrasts, np.asarray([block for block, _, _ in panels])[chosen])


@dataclass(frozen=True)
class OperatingCharacteristics:
    repetitions: int
    d_rejection: float
    g_marginal_rejection: float
    sequence_pass: float
    whole_rule_pass: float


def operating_characteristics(
    contrasts: np.ndarray, *, practical_eligible: bool | Sequence[bool],
    margin: float = 0.05, alpha: float = 0.05, method: str = "t",
) -> OperatingCharacteristics:
    """Evaluate a candidate rule on prespecified simulated block draws.

    Input shape is (repetitions, blocks, [D, G]). Call separately at the D-null
    boundary, at the G-null boundary with viable D, and under meaningful
    alternatives. The caller specifies the population, including any skew,
    saturation, failure scores or dependencies. Practical eligibility is one
    Boolean per replicate, or a constant for an explicitly conditional check.
    Here marginal G rejection is a calibration diagnostic, not a claim.
    """
    _probability(margin, "margin")
    values = np.asarray(contrasts, dtype=float)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[2] != 2:
        raise ValueError("expected nonempty (repetitions, blocks, [D, G]) draws")
    practical = np.asarray(practical_eligible)
    if practical.dtype.kind != "b" or practical.shape not in ((), (len(values),)):
        raise ValueError("need Boolean practical eligibility for each simulated repetition")
    d_pass = _lower_bounds(values[:, :, 0], alpha, method) > -margin
    g_pass = _lower_bounds(values[:, :, 1], alpha, method) > 0
    sequence = d_pass & g_pass
    return OperatingCharacteristics(len(values), float(d_pass.mean()), float(g_pass.mean()),
                                    float(sequence.mean()), float((practical & sequence).mean()))
