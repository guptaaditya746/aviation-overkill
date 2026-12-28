from functools import lru_cache
import numpy as np
import pandas as pd


def slope(x):
    t = np.arange(len(x), dtype=float)
    t -= t.mean()
    return t @ x / max(1, t @ t)


def shares(rows):
    return rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-8)



def align_months(blocks, origins, t):
    """Turn past yearly blocks so that position i is the same calendar month as at issue date t.

    A block that starts in May must be shifted before it is compared with one that starts in
    January. The last axis holds the months, the first axis the origins.
    """
    out = np.empty(np.shape(blocks), dtype=float)
    for i, (block, o) in enumerate(zip(np.asarray(blocks, dtype=float), origins)):
        years = block.reshape(*block.shape[:-1], -1, 12)
        out[i] = np.roll(years, (o - t) % 12, axis=-1).reshape(block.shape)
    return out


def regimes(y):
    # Monthly log changes of the rolling 12-month total, every third one, scaled within this origin.
    totals = np.convolve(y, np.ones(12), "valid")
    g = np.diff(np.log(np.maximum(totals, 1)))[::-1][::3][::-1].copy()
    g = (g - g.mean()) / (g.std() + 1e-6)
    n = len(g)
    costs = np.full((n + 1, n + 1), np.inf)
    for i in range(n - 2):
        a = g[i:]
        m = np.arange(1, len(a) + 1)
        costs[i, i + 3 :] = (np.cumsum(a * a) - np.cumsum(a) ** 2 / m)[2:]
    # Exact penalized segmentation with a minimum segment length.
    dp = np.full((6, n + 1), np.inf)
    dp[0, 0] = 0
    prev = np.zeros_like(dp, dtype=int)
    for k in range(1, 6):
        for j in range(3 * k, n + 1):
            v = dp[k - 1, :j] + costs[:j, j]
            prev[k, j] = np.argmin(v)
            dp[k, j] = v.min()
    k = int(np.argmin(dp[:, n] + np.arange(6) * 2 * np.log(n)))
    cuts = []
    j = n
    while k > 1:
        j = prev[k, j]
        cuts.append(j)
        k -= 1
    binary = []

    def split(lo, hi):
        if hi - lo < 6 or len(binary) >= 4:
            return
        scores = costs[lo, lo + 3 : hi - 2] + costs[lo + 3 : hi - 2, hi]
        b = lo + 3 + scores.argmin()
        if costs[lo, hi] - scores.min() > 2 * np.log(n):
            binary.append(b)
            split(lo, b)
            split(b, hi)

    split(0, n)
    # Bayesian online run-length filtering, normal prior on mean, unit variance.
    prob = np.ones(1)
    sums = np.zeros(1)
    for x in g:
        size = np.arange(len(prob)) + 1
        likelihood = np.exp(-0.5 * (x - sums / size) ** 2 / (1 + 1 / size)) / np.sqrt(
            1 + 1 / size
        )
        prob = np.r_[np.exp(-x * x / 4) / np.sqrt(2) / 12, prob * likelihood * 11 / 12]
        prob /= prob.sum()
        sums = np.r_[0, sums + x]
    cusum = np.cumsum(g)
    return dict(
        pelt=sorted(cuts),
        binary=sorted(binary),
        online=[n - max(1, int(prob.argmax()))],
        cusum=[int(np.abs(cusum).argmax() + 1)],
        rolling=[n - 4 if abs(g[-4:].mean() - g[:-4].mean()) > 0.6 else 0],
        n=n,
    )


def state(y):
    d = y[12:] - y[:-12]
    z = y[-36:].reshape(3, 12)
    return np.array(
        [
            d[-12:].mean(),
            np.diff(d[-24:].reshape(2, 12).mean(1))[0],
            z.mean(0).std(),
            d.std(),
            slope(y[-24:]) - slope(y),
            np.corrcoef(d[1:], d[:-1])[0, 1],
            np.max(np.abs(np.cumsum(d - d.mean()))) / len(d),
            np.abs(d[-12:]).mean(),
        ]
    )


@lru_cache(None)
def calendar(n):
    dates = pd.date_range("1999-01-01", periods=n, freq="MS")
    return np.array(
        [
            [
                d.days_in_month,
                int(d.is_leap_year),
                *np.bincount(
                    (np.arange(d.days_in_month) + d.weekday()) % 7, minlength=7
                ),
            ]
            for d in dates
        ]
    )


@lru_cache(12000)
def feature_row(history, h, offset=0):
    x = np.asarray(history)
    # x ends exactly at the simulated issue date. h is one-based.
    m = (offset + len(x) + h - 1) % 12
    a = x[-36:][::-1]
    dif = a[:-12] - a[12:]
    blocks = []
    for k in (3, 6, 12, 24, 36):
        b = a[:k]
        blocks.extend(
            [
                b.mean(),
                np.median(b),
                b.std(),
                *np.quantile(b, [0.1, 0.9]),
                slope(b[::-1]),
                np.median(np.diff(b[::-1])),
                b.max() - b.min(),
            ]
        )
    years = x[-36:].reshape(3, 12)
    return np.r_[
        a,
        dif,
        dif[:12] - dif[12:],
        dif / (1 + a[12:]),
        blocks,
        abs(np.fft.rfft(a)),
        years.sum(1),
        shares(years).ravel(),
        h,
        h * h,
        np.eye(12)[m],
        calendar(252)[offset + len(x) + h - 1],
        state(x),
        a / (1 + a.mean()),
        (a - a.mean()) / (a.std() + 1),
        x[-12:][(h - 1) % 12],
    ]


def design(t, k, dyn=False, cal=False):
    phase = t[:, None] * np.arange(1, k + 1) * np.pi / 6
    f = np.c_[np.sin(phase), np.cos(phase)]
    z = np.c_[np.ones(len(t)), t / 12, f]
    if dyn:
        z = np.c_[z, f * t[:, None] / 12]
    if cal:
        z = np.c_[z, calendar(252)[t.astype(int) % 252] - calendar(252).mean(0)]
    return z
