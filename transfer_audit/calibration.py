"""Post hoc calibration-pool stress test on the same biopsy-confirmed holdouts."""

import numpy as np

from .core import _positive, cutoff


def calibration_pool(data, repeats=30):
    """Compare calibration case mix. The matched controls are not deployment rules."""
    _positive(repeats, "repeats")
    x, y, h, bio = data.matrix, data.y, data.site, data.biopsy
    if bio is None or not bio[y].all() or not (bio & ~y).any():
        raise ValueError(
            "the biopsy subset must contain all positives and some negatives"
        )
    rng = np.random.default_rng(84901)
    arms = ["HAM", "full", "site_n", "site_n_pos", "biopsy"]
    rates = np.zeros((len(arms), len(x), 2))
    for cal, held in data.partitions():
        test = held & bio
        bi = np.flatnonzero(cal & bio)
        if not len(bi):
            raise ValueError("no biopsy cases in a calibration fold")
        pools = [np.flatnonzero(cal & (h == v)) for v in np.unique(h)]
        positive = np.flatnonzero(cal & y)
        negatives = [v[~y[v]] for v in pools]
        boundaries = [data.source.reshape(-1, 1), cutoff(x[:, cal])[:, None]]
        # Controls preserve per-site biopsy counts. The second also fixes positives.
        for groups, prefix in ((pools, []), (negatives, [positive])):
            quotas = [int(bio[v].sum()) for v in groups]
            values = []
            for _ in range(repeats):
                ix = np.concatenate(
                    prefix
                    + [rng.choice(v, k, replace=False) for v, k in zip(groups, quotas)]
                )
                if len(ix) != len(bi) or not cal[ix].all():
                    raise RuntimeError("invalid matched calibration pool")
                values.append(cutoff(x[:, ix]))
            boundaries.append(np.stack(values, axis=1))
        boundaries.append(cutoff(x[:, bi])[:, None])
        for outcome, mask in enumerate([test & y, test & ~y]):
            scores = np.sort(x[:, mask], axis=1)
            for i, th in enumerate(boundaries):
                rates[i, :, outcome] += np.array(
                    [
                        len(v) - np.searchsorted(v, b, side="right").mean()
                        for v, b in zip(scores, th)
                    ]
                )
    rates *= 100 / (data.appearances * np.array([y.sum(), (bio & ~y).sum()]))
    return [
        dict(
            condition=name,
            se=r[:, 0].mean(),
            biopsy_fpr=r[:, 1].mean(),
            se_vs_ham_pp=(r[:, 0] - rates[0, :, 0]).mean(),
            lower_than_ham=int((r[:, 0] < rates[0, :, 0]).sum()),
            matched_draws=repeats if name in arms[2:4] else 1,
        )
        for name, r in zip(arms, rates)
    ]
