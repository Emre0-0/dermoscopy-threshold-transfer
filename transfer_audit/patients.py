"""Patient coverage of a fixed list and held-out flags; no record-level output."""

import numpy as np

from .core import _codes, _group_value, _positive, cutoff


def uniform_reference(weights, sizes, n, k):
    # Choose k of n images without replacement. A patient with m images
    # is not represented with probability product_{j=0}^{m-1} (n-k-j)/(n-j).
    j = np.arange(sizes.max())[None, :]
    den = n[:, None] - j
    v = np.maximum(0, den - k[:, None]) / np.maximum(1, den)
    coverage = 1 - np.cumprod(v, axis=1)
    unique, counts = np.unique(sizes, return_inverse=True)
    hist = np.stack(
        [weights[:, counts == i].sum(axis=1) for i in range(len(unique))], axis=1
    )
    return (hist * coverage[:, unique - 1]).sum(axis=1) / weights.sum(axis=1)


def selected_patients(weights, order, k):
    # Each sampled copy of a patient brings its entire image sequence.
    # Only the first ranked image of that patient can add a new copy.
    stop = min(len(order), int(k.max() * 1.25) + 12)
    while True:
        tally = weights[:, order[:stop]].cumsum(axis=1, dtype=np.int32)
        if (tally[:, -1] >= k).all():
            break
        if stop == len(order):
            raise AssertionError("insufficient images")
        stop = min(2 * stop, len(order))
    _, first = np.unique(order[:stop], return_index=True)
    width = weights[:, order[first]]
    # At a boundary inside repeated copies of one image, take only slots left.
    return np.clip(k[:, None] - tally[:, first] + width, 0, width).sum(axis=1)


def _draws(strata, seed, total):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for start in range(0, total, 100):
        w = np.zeros((min(100, total - start), len(strata)), dtype=np.int32)
        for g in groups:
            w[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=len(w))
        assert (w.sum(axis=1) == len(strata)).all()
        yield w


def _endpoints(pid, y, indices, positive):
    seen = np.bincount(pid[indices], minlength=len(positive)) > 0
    hits = np.bincount(pid[indices[y[indices]]], minlength=len(positive)) > 0
    return seen.mean(), seen[positive].mean(), hits[positive].mean()


def fixed_list(data, draws=5000, seed=70120):
    """Pooled top decile. Resample patient groups and rebuild lists at fixed scores."""
    _positive(draws, "draws")
    if data.patient is None or len(data.y) < 10:
        raise ValueError("fixed list requires patient codes and at least ten images")
    pid, y, x = data.patient, data.y, data.matrix
    n, k = len(pid), len(pid) // 10
    groups = _codes(data.cluster, n, "cluster")
    unit = _group_value(pid, groups, "a patient spans clusters")
    strata = _group_value(groups, data.site, "a cluster spans sites")
    p = len(unit)
    positive = np.bincount(pid[y], minlength=p) > 0
    sizes = np.bincount(pid).astype(np.int32)
    base = uniform_reference(
        np.ones((1, p), np.int32), sizes, np.array([n]), np.array([k])
    )[0]
    rank = np.argsort(-x, axis=1, kind="stable")
    obs = np.array([_endpoints(pid, y, ids[:k], positive) for ids in rank])
    frac, any_rate, hit_rate = obs.mean(axis=0)
    tied = int(
        (
            np.ptp(np.take_along_axis(x, rank[:, k - 1 : k + 1], axis=1), axis=1) == 0
        ).sum()
    )
    out = dict(
        images=n,
        patients=p,
        units=len(strata),
        selected=k,
        quota_pct=100 * k / n,
        imgs_per_patient=n / p,
        uniform_pct=100 * base,
        difference_pp=100 * (frac - base),
        all_patients_pct=100 * frac,
        mel_patients=int(positive.sum()),
        any_pct=100 * any_rate,
        hit_pct=100 * hit_rate,
        gap_pp=100 * (any_rate - hit_rate),
        mean_patients=p * frac,
        min_patients=round(p * obs[:, 0].min()),
        max_patients=round(p * obs[:, 0].max()),
        boundary_ties=tied,
        bootstrap_draws=draws,
        bootstrap_seed=seed,
    )
    samples = []
    order = pid[rank].astype(np.int32)
    for w0 in _draws(strata, seed, draws):
        w = w0[:, unit]
        m = w @ sizes
        count = m // 10
        null = uniform_reference(w, sizes, m, count)
        coverage = np.stack([selected_patients(w, r, count) for r in order], axis=1)
        avg = coverage.mean(axis=1) / w.sum(axis=1)
        samples.append(np.column_stack([avg, null, avg - null]))
    lo, hi = np.percentile(np.concatenate(samples) * 100, [2.5, 97.5], axis=0)
    for j, name in enumerate(["patients", "uniform", "diff"]):
        out[name + "_lo"], out[name + "_hi"] = lo[j], hi[j]
    return out


def heldout_patients(data):
    """Patients with any alert versus patients with a melanoma image flagged."""
    if data.patient is None:
        raise ValueError("patient codes required")
    pid, y, x = data.patient, data.y, data.matrix
    p = int(pid.max()) + 1
    group = np.bincount(pid[y], minlength=p) > 0
    peaks = np.full((len(x), p), -np.inf)
    positive = peaks.copy()
    for i, row in enumerate(x):
        np.maximum.at(peaks[i], pid, row)
        np.maximum.at(positive[i], pid[y], row[y])

    def count(boundary, eligible):
        selected = (peaks > boundary[:, None]) & eligible
        hits = (positive > boundary[:, None]) & eligible
        return np.array([selected.sum(), selected[:, group].sum(), hits.sum()])

    denom = np.array([p, group.sum(), group.sum()]) * len(x)
    original = 100 * count(data.source.reshape(-1), np.ones(p, dtype=bool)) / denom
    counts = np.zeros(3)
    for cal, held in data.partitions():
        eligible = _group_value(pid, held, "a patient crosses folds")
        counts += count(cutoff(x[:, cal]), eligible)
    held = 100 * counts / (denom * data.appearances)
    fixed = 100 * np.mean(
        [
            _endpoints(pid, y, r[: len(y) // 10], group)
            for r in np.argsort(-x, axis=1, kind="stable")
        ],
        axis=0,
    )
    return dict(
        patients=p,
        mel_patients=int(group.sum()),
        source_all=original[0],
        source_any=original[1],
        source_hit=original[2],
        held_all=held[0],
        held_any=held[1],
        held_hit=held[2],
        held_gap=held[1] - held[2],
        held_all_minus_fixed=held[0] - fixed[0],
        held_hit_minus_fixed=held[2] - fixed[2],
    )
