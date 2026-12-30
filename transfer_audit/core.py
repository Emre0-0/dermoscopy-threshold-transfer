"""Threshold-transfer analyses on aligned, precomputed scores. No image access."""

from dataclasses import dataclass

import numpy as np


def _positive(n, name):
    if (
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")


def _binary(a, n, field):
    a = np.asarray(a)
    if a.shape != (n,) or a.dtype.kind not in "biuf" or not np.isin(a, (0, 1)).all():
        raise ValueError(f"{field} must be a binary vector aligned with images")
    return a.astype(bool)


def _codes(a, n, field):
    """Integer codes in first-observed order (also the bootstrap ordering)."""
    a = np.asarray(a)
    if a.shape != (n,) or a.dtype.kind not in "iu" or (a < 0).any():
        raise ValueError(f"{field} must contain one nonnegative integer code per image")
    _, first, inverse = np.unique(a, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse]


def _group_value(group, value, message):
    out = np.empty(group.max() + 1, dtype=value.dtype)
    out[group] = value
    if not np.array_equal(out[group], value):
        raise ValueError(message)
    return out


@dataclass
class Cohort:
    """One cohort and architecture. Scores have axes split, seed, image."""

    scores: np.ndarray
    source: np.ndarray
    y: np.ndarray
    cluster: np.ndarray
    folds: np.ndarray
    site: np.ndarray | None = None
    patient: np.ndarray | None = None
    biopsy: np.ndarray | None = None

    def __post_init__(self):
        x = np.asarray(self.scores)
        c = np.asarray(self.source)
        if x.ndim != 3 or min(x.shape) < 1 or x.shape[1] < 2 or c.shape != x.shape[:2]:
            raise ValueError("expected scores[S,T,N] with T >= 2 and source[S,T]")
        if any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in (x, c)):
            raise ValueError("scores and source cutoffs must be finite real numbers")
        self.scores, self.source = x.astype(float), c.astype(float)
        n = x.shape[-1]
        self.y = _binary(self.y, n, "y")
        if self.y.all() or not self.y.any():
            raise ValueError("both outcome classes are required")
        # Preserve the supplied ordering of cluster keys for the crossed resampling.
        self.cluster = np.asarray(self.cluster)
        group = _codes(self.cluster, n, "cluster")
        self.site = (
            np.zeros(n, dtype=int)
            if self.site is None
            else _codes(self.site, n, "site")
        )
        _group_value(group, self.site, "a cluster spans multiple sites")
        self.folds = np.asarray(self.folds)
        if (
            self.folds.ndim != 2
            or self.folds.shape[1] != n
            or len(self.folds) == 0
            or self.folds.dtype.kind not in "iu"
        ):
            raise ValueError("folds must be an integer array with shape [repeats,N]")
        for f in self.folds:
            if not np.array_equal(np.unique(f), np.arange(5)):
                raise ValueError(
                    "each repeat needs all five folds numbered 0 through 4"
                )
            _group_value(group, f, "a cluster crosses folds")
        if self.patient is not None:
            self.patient = _codes(self.patient, n, "patient")
            _group_value(self.patient, group, "a patient spans multiple clusters")
        if self.biopsy is not None:
            self.biopsy = _binary(self.biopsy, n, "biopsy")

    @property
    def matrix(self):
        return self.scores.reshape(-1, len(self.y))

    @property
    def appearances(self):
        return 4 * len(self.folds)

    def partitions(self):
        for f in self.folds:
            for j in range(5):
                yield f == j, f != j


def cutoff(calibration, percent=10):
    """Flag strictly above the (floor(n*percent/100)+1)-th largest value."""
    _positive(percent, "percent")
    a = np.asarray(calibration)
    if percent >= 100 or not a.ndim or not a.shape[-1]:
        raise ValueError("use 1 to 99 percent and a nonempty calibration set")
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("calibration scores must be finite real numbers")
    k = a.shape[-1] * int(percent) // 100
    index = a.shape[-1] - 1 - k
    return np.partition(a, index, axis=-1)[..., index]


def random_reference(original, requested):
    """Expected flag probability after uniform additions or removals, row by row."""
    original = np.asarray(original)
    requested = np.asarray(requested)
    if (
        original.ndim != 2
        or original.dtype.kind != "b"
        or requested.shape != (len(original),)
        or requested.dtype.kind not in "iu"
        or (requested < 0).any()
        or (requested > original.shape[1]).any()
    ):
        raise ValueError("expected boolean flags and feasible integer counts")
    a = original.sum(axis=1)
    b = requested.astype(np.int64)
    keep = np.minimum(1, b / np.maximum(1, a))
    add = np.maximum(0, b - a) / np.maximum(1, original.shape[1] - a)
    return np.where(original, keep[:, None], add[:, None])


def _weighted(values, groups, draws, crossed):
    """Paired cluster bootstrap; optionally cross the split and seed axes."""
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    n = len(counts)
    totals = np.stack(
        [np.bincount(idx, weights=row) for row in values.reshape(-1, len(groups))],
        axis=1,
    )
    rng = np.random.default_rng(12 if crossed else 11)
    result = []
    for i in range(0, draws, 500):
        size = min(500, draws - i)
        w = rng.multinomial(n, np.ones(n) / n, size)
        means = w @ totals / (w @ counts)[:, None]
        if crossed:
            s, t = values.shape[1:3]
            sw = rng.multinomial(s, np.ones(s) / s, size) / s
            tw = rng.multinomial(t, np.ones(t) / t, size) / t
            means = np.einsum("bast,bs,bt->ba", means.reshape(size, -1, s, t), sw, tw)
        result.append(means)
    return np.quantile(np.concatenate(result), [0.025, 0.975], axis=0)


def _seed_summary(decisions):
    t = decisions.shape[1]
    v = decisions.sum(axis=1)
    missed = (v == 0).mean(axis=0)
    disagreement = (v * (t - v)).mean(axis=0) / (t * (t - 1) / 2)
    return missed, disagreement


def compare(data, percent=10, draws=5000):
    """Paired sensitivity contrasts, shared misses and seed disagreement (% or pp)."""
    _positive(draws, "draws")
    s, t, n = data.scores.shape
    x, y = data.matrix, data.y
    cuts = data.source.reshape(-1)
    source = x > cuts[:, None]
    local = np.zeros_like(x)
    reference = np.zeros((s * t, int(y.sum())))
    miss = np.zeros(n)
    disagree = np.zeros(n)
    lower = higher = 0
    for cal, held in data.partitions():
        boundary = cutoff(x[:, cal], percent)
        lower += int((boundary < cuts).sum())
        higher += int((boundary > cuts).sum())
        selected = x[:, held] > boundary[:, None]
        local[:, held] += selected
        a, b = _seed_summary(selected.reshape(s, t, -1))
        miss[held] += a
        disagree[held] += b
        # Calibration is pooled; the reference budget is matched within site.
        for g in np.unique(data.site):
            mask = (data.site == g) & held
            if not mask.any():
                continue
            requested = selected[:, mask[held]].sum(axis=1)
            expected = random_reference(source[:, mask], requested)
            reference[:, mask[y]] += expected[:, y[mask]]
    local /= data.appearances
    reference /= data.appearances
    miss /= data.appearances
    disagree /= data.appearances
    old, old_diff = _seed_summary(source.reshape(s, t, n))
    delta = np.stack([local[:, y] - source[:, y], local[:, y] - reference]).reshape(
        2, s, t, -1
    )
    main_ci = _weighted(delta, data.cluster[y], draws, True)
    shared = np.stack([old[y], miss[y], miss[y] - old[y]])
    miss_ci = _weighted(shared, data.cluster[y], draws, False)
    result = dict(
        pct=int(percent),
        lower=lower,
        higher=higher,
        equal=5 * len(data.folds) * s * t - lower - higher,
        images=n,
        positive=int(y.sum()),
        source_flags=100 * source.mean(),
        local_flags=100 * local.mean(),
        source_se=100 * source[:, y].mean(),
        local_se=100 * local[:, y].mean(),
        random_se=100 * reference.mean(),
        source_fpr=100 * source[:, ~y].mean(),
        local_fpr=100 * local[:, ~y].mean(),
        source_disagreement=100 * old_diff.mean(),
        local_disagreement=100 * disagree.mean(),
    )
    for j, name in enumerate(["source", "random"]):
        result["delta_" + name] = 100 * delta[j].mean()
        result[name + "_lo"], result[name + "_hi"] = 100 * main_ci[:, j]
    for j, name in enumerate(["source_miss", "local_miss", "miss_change"]):
        result[name] = 100 * shared[j].mean()
        result[name + "_lo"], result[name + "_hi"] = 100 * miss_ci[:, j]
    return result
