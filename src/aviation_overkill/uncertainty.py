import numpy as np
from .features import align_months, shares


def simulate(y, P, T, F, origins, seed=746):
    rng = np.random.default_rng(seed)
    n = 50000
    # Draw trend shocks and block errors from the available sequences.
    rows = y[len(y) % 12 :].reshape(-1, 12)
    total = rows.sum(1)
    g = np.diff(np.log(total))
    slopes = np.array(
        [np.polyfit(np.arange(i), total[-i:], 1)[0] for i in range(3, len(rows) + 1)]
    )
    trend = rng.choice(slopes - slopes.mean(), 10000)
    residual = align_months(T - P.mean(1), origins, len(y)).reshape(-1, 12)
    centered = residual - residual.mean(1, keepdims=True)
    seasonal = shares(rows)
    deviations = seasonal - seasonal.mean(0)
    seasonal_draw = deviations[rng.integers(len(rows), size=(10000, 3))]
    # Three resampled years form one path.
    block = centered[rng.integers(len(centered), size=(5000, 3))]
    parameter = rng.dirichlet(np.ones(len(F)) * 2, 5000) @ F
    thresholds = np.quantile(g, [0.15, 0.4, 0.6, 0.85])
    membership = np.digitize(g, thresholds)
    prob = np.ones(5)
    for i, j in zip(membership[:-1], membership[1:]):
        if membership[-1] == i:
            prob[j] += 1
    prob /= prob.sum()
    rates = np.array(
        [
            np.median(g[membership == i]) if np.any(membership == i) else g.mean()
            for i in range(5)
        ]
    )
    scenario = rng.choice(rates, 10000, p=prob)
    horizon = np.arange(1, 4)[None, :, None]
    mix = parameter[rng.integers(5000, size=n)].reshape(n, 3, 12)
    growth_shift = (scenario[rng.integers(10000, size=n)] - g.mean())[:, None, None]
    mix = mix * np.exp(np.clip(0.4 * growth_shift * horizon, -0.8, 0.8))
    mix += 0.35 * trend[rng.integers(10000, size=n), None, None] * horizon / 12
    mix += 0.5 * seasonal_draw[rng.integers(10000, size=n)] * mix.sum(2, keepdims=True)
    mix += block[rng.integers(5000, size=n)]
    paths = np.maximum(mix.reshape(n, 36), 0)
    return paths, dict(
        probability=prob,
        rates=rates,
        trend=10000,
        seasonal=10000,
        parameters=5000,
        blocks=5000,
        scenarios=10000,
        combined=n,
    )


def intervals(errors):
    # Finite-sample marginal order statistics. Overlap invalidates exchangeable coverage claims.
    n = len(errors)
    i = min(n - 1, int(np.ceil(0.8 * (n + 1))) - 1)
    return np.sort(abs(errors), axis=0)[i]


def confidence(error, seed=746):
    # Paired circular block bootstrap over origins with 36-month overlap.
    rng = np.random.default_rng(seed)
    n = len(error)
    starts = rng.integers(n, size=(2000, int(np.ceil(n / 9)), 1))
    ids = ((starts + np.arange(9)) % n).reshape(2000, -1)[:, :n]
    mae = abs(error).mean(2)
    draws = mae[ids].mean(1)
    best = mae.mean(0).argmin()
    diff = draws - draws[:, [best]]
    observed = mae.mean(0) - mae.mean(0)[best]
    centered = diff - observed
    bound = np.quantile(centered.max(1), 0.95)
    return dict(
        block=9,
        draws=len(ids),
        difference=observed,
        retained=np.where(observed <= bound)[0],
        interval=np.quantile(diff, [0.05, 0.95], axis=0),
        caution="Overlapping folds, exploratory uncertainty only.",
    )
