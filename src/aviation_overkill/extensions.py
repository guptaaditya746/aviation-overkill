"""Small-sample extensions. All inputs end at the issue date."""

import numpy as np
from scipy.special import softmax
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct
from .features import align_months, shares


def partial_pool(y):
    # Gaussian random effects on log shares. Each month's intercept and slope
    # shrink toward a common seasonal template with a shared variance prior.
    rows = y[len(y) % 12 :].reshape(-1, 12)
    logs = np.log(shares(rows))
    center = logs.mean(0)
    x = np.arange(len(rows)) - len(rows) + 1
    D = np.c_[np.ones(len(rows)), x]
    noise = max(1e-6, np.var(np.diff(logs, axis=0)) / 2)
    raw = np.linalg.lstsq(D, logs - center, rcond=None)[0]
    prior = np.diag(np.maximum(np.var(raw, axis=1), [0.001, 0.00002]))
    posterior = np.linalg.inv(D.T @ D / noise + np.linalg.inv(prior))
    mu = posterior @ D.T @ (logs - center) / noise
    profile = softmax(center + np.c_[np.ones(3), np.arange(1, 4)] @ mu, axis=1)
    return profile, posterior


def gp_mixture(y):
    # Compare local smooth growth and continued linear growth by marginal likelihood.
    r = y[len(y) % 12 :].reshape(-1, 12)
    totals = r.sum(1)
    t = np.arange(len(r) + 3)[:, None].astype(float)
    experts = []
    evidence = []
    for kernel in [RBF(3.0), DotProduct() + RBF(4.0), DotProduct() + RBF(1.0)]:
        fit = GaussianProcessRegressor(
            kernel, alpha=0.03, normalize_y=True, optimizer=None
        )
        fit.fit(t[:-3], totals)
        experts.append(fit.predict(t[-3:]))
        evidence.append(fit.log_marginal_likelihood_value_)
    return softmax(evidence) @ np.array(experts)


def extra_methods(y, origins, P, T, F, ref):
    # Thin to disjoint blocks for the likelihood and integrate an unknown
    # Gaussian forecast error variance with an inverse-gamma prior.
    keep = []
    for i in reversed(range(len(origins))):
        if not keep or origins[i] + 36 <= origins[keep[-1]]:
            keep.append(i)
    residual = P[keep] - T[keep, None]
    s2 = max(1.0, np.mean(residual**2))
    a, b = 2.0, s2
    # Annual blocks carry one unit of evidence each.
    ss = (residual**2).reshape(len(keep), len(F), 3, 12).mean(3).sum((0, 2))
    posterior = softmax(-(a + 1.5 * len(keep)) * np.log(b + 0.5 * ss))
    profile, cov = partial_pool(y)
    ets = F[ref].reshape(3, 12)
    totals = gp_mixture(y)
    output = dict(
        bma=posterior @ F,
        gp_mixture=(totals[:, None] * profile).ravel(),
        pooled_season=(ets.sum(1, keepdims=True) * profile).ravel(),
    )
    # Residual seasonal corrections around reconciled totals.
    previous = align_months(P[:, ref], origins, len(y)).reshape(-1, 12)
    target = align_months(T, origins, len(y)).reshape(-1, 12)
    residual_share = shares(target) - shares(previous)
    delta = np.median(residual_share, 0) * len(keep) / (len(keep) + 5)
    output["bayes_reconciled"] = (
        shares(np.maximum(profile + delta, 1e-6)) * ets.sum(1, keepdims=True)
    ).ravel()
    return output, dict(mature=keep, posterior=posterior, seasonal_covariance=cov)


def ablations(P, T, X, configs):
    # Repeat selection after removing individual components.
    groups = np.array([c["group"] for c in configs])
    loss = np.abs(P - T[:, None]).mean((0, 2))
    out = {}
    for g in np.unique(groups):
        pool = np.where(groups != g)[0]
        if len(pool):
            out["omit_" + g] = X[pool[loss[pool].argsort()[:5]]].mean(0)
    out["all_groups"] = X[loss.argsort()[:5]].mean(0)
    return out


def pelt(y):
    """Pruned exact linear time segmentation with squared-error cost."""
    logtotal = np.log(np.convolve(y, np.ones(12), "valid"))
    x = np.diff(logtotal)
    x = (x - x.mean()) / (x.std() + 1e-8)
    n = len(x)
    S = np.r_[0, np.cumsum(x)]
    Q = np.r_[0, np.cumsum(x**2)]
    penalty = 3 * np.log(n)
    best = np.zeros(n + 1)
    best[0] = -penalty
    parent = np.zeros(n + 1, dtype=int)
    pool = np.array([0])
    for stop in range(1, n + 1):
        loss = Q[stop] - Q[pool] - (S[stop] - S[pool]) ** 2 / (stop - pool)
        costs = best[pool] + loss
        winner = costs.argmin()
        best[stop] = costs[winner] + penalty
        parent[stop] = pool[winner]
        pool = np.r_[pool[costs <= best[stop]], stop]
    cutoff = n
    breaks = []
    while parent[cutoff]:
        cutoff = int(parent[cutoff])
        breaks.append(cutoff + 12)
    return sorted(breaks)


def budget_report(runtime, elapsed, stage_times):
    measured = {
        "statistics": 0.0,
        "hierarchy": 0.0,
        "ensembles": 0.0,
        "regimes": 0.0,
        "trees": 0.0,
        "simulation": 0.0,
        "neural": 0.0,
    }
    quotas = dict(zip(measured, [0.25, 0.20, 0.20, 0.15, 0.10, 0.07, 0.03]))
    groups = {
        "hierarchy": "hierarchy",
        "growth": "hierarchy",
        "regime": "regimes",
        "tree": "trees",
        "neural": "neural",
    }
    for family, seconds in runtime.items():
        measured[groups.get(family, "statistics")] += float(seconds)
    measured["ensembles"] = stage_times["ensembles"]
    measured["simulation"] = stage_times["simulation"]
    return dict(
        target_share=quotas,
        component_seconds=measured,
        wall_seconds=elapsed,
        notes="Fit times include cached runs. Shares are budget targets. Halving reallocates work after each stage.",
    )
