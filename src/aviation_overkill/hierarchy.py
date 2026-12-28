import numpy as np
from scipy.optimize import linprog
from .features import shares, slope, regimes


def extrapolate(series, steps, kind, damping):
    s = np.maximum(series, 1.0)
    t = np.arange(1, steps + 1)
    delta = np.diff(s)
    growth = np.diff(np.log(s))
    rate = np.median(growth[-4:])
    change = slope(s)
    horizon = np.cumsum(damping ** (t - 1))
    if kind == "drift":
        return s[-1] + change * horizon
    if kind == "linear":
        return s.mean() + change * ((len(s) - 1) / 2 + horizon)
    if kind == "exp":
        return s[-1] * np.exp(np.clip(rate * horizon, -1, 1))
    if kind in ("logistic", "gompertz"):
        # Infer carrying capacity from observed relative growth with shrinkage.
        x = s[:-1] / s.max() if kind == "logistic" else np.log(s[:-1] / s.max())
        beta = min(-0.01, (x - x.mean()) @ growth / ((x - x.mean()) @ x + 0.1))
        intercept = growth.mean() - beta * x.mean()
        limit = (
            np.clip(-intercept / beta, 1.03, 3)
            if kind == "logistic"
            else np.exp(np.clip(-intercept / beta, 0.03, 1.1))
        )
        cap = limit * s.max()
        if kind == "logistic":
            return cap / (1 + (cap / s[-1] - 1) * np.exp(-intercept * horizon))
        return cap * np.exp(np.log(s[-1] / cap) * np.exp(beta * horizon))
    if kind == "analog":
        if len(s) < 5:
            return s[-1] + np.median(delta) * horizon
        distance = np.abs(growth[:-1] - growth[-1])
        rate = np.average(growth[1:], weights=1 / (0.02 + distance))
        return s[-1] * np.exp(np.clip(rate * horizon, -1, 1))
    if kind == "piecewise":
        b = (
            min(
                range(2, len(s) - 1),
                key=lambda j: sum(
                    np.linalg.lstsq(
                        np.c_[
                            np.ones(len(s)),
                            np.arange(len(s)),
                            np.maximum(0, np.arange(len(s)) - j),
                        ],
                        s,
                        rcond=None,
                    )[1]
                ),
            )
            if len(s) >= 5
            else 0
        )
        change = 0.6 * slope(s[b:]) + 0.4 * change
    if kind == "flat":
        change = 0.0
    if kind == "accelerate":
        change += 0.5 * (np.mean(delta[-2:]) - np.mean(delta))
    if kind == "robust":
        change = np.median(delta)
    return s[-1] + change * horizon


def profile(rows, kind, alpha):
    p = shares(rows)
    n, m = p.shape
    w = np.exp(np.linspace(-3, 0, n))
    anchor = np.average(p, axis=0, weights=w)
    if kind == "last":
        q = p[-1]
    elif kind == "median":
        q = np.median(p, axis=0)
    elif kind == "analog":
        dist = np.linalg.norm(p[:-1] - p[-1], axis=1)
        q = np.average(p[1:], axis=0, weights=1 / (dist + 0.001))
    elif kind == "bayes":
        # Empirical Bayes Dirichlet approximation from between-year dispersion.
        concentration = np.median(anchor * (1 - anchor) / (p.var(0) + 1e-8) - 1)
        prior = np.clip(concentration, 1, 1e6) * alpha
        q = (rows[-1] + prior * anchor) / (rows[-1].sum() + prior)
    elif kind == "functional":
        _, _, v = np.linalg.svd(p - p.mean(0), full_matrices=False)
        basis = v[:2].T
        factors = (p - p.mean(0)) @ basis
        q = p.mean(0) + (factors[-1] + slope(factors) * 1.5) @ basis.T
    elif kind == "dynamic":
        q = anchor + np.arange(1, 4)[:, None] * slope(p) / (1 + alpha)
    else:
        q = anchor
    return shares(np.maximum(np.broadcast_to(q, (3, m)), 1e-6))


def allocate(y, period, kind, season, damping, alpha):
    rows = y.reshape(-1, 12)
    totals = rows.reshape(len(rows), 12 // period, period).sum(2)
    future = np.array([extrapolate(z, 3, kind, damping) for z in totals.T]).T
    p = profile(rows, season, alpha).reshape(3, -1, period)
    return (np.maximum(future, 0)[:, :, None] * p / p.sum(2, keepdims=True)).ravel()


def aggregate(period):
    return np.kron(np.eye(36 // period), np.ones((1, period)))


def hierarchy(y, c):
    kind, season, damp, a = c["growth"], c["profile"], c["damp"], c["alpha"]
    mode = c["method"]
    if mode == "rolling":
        annual = np.convolve(y, np.ones(12), "valid")
        target = extrapolate(annual, 36, kind, damp ** (1 / 12))
        history = list(y)
        for total in target:
            history.append(max(0, total - sum(history[-11:])))
        return np.array(history[-36:])
    if mode == "window_blend":
        return np.mean(
            [allocate(y[-w:], 12, kind, season, damp, a) for w in [36, 72, 144]], 0
        )
    if mode == "adaptive":
        b = regimes(y)
        w = max(36, 12 * int(np.ceil((b["n"] - max(b["pelt"] or [0])) / 4)))
        return allocate(y[-w:], 12, kind, season, damp, a)
    if mode in ("annual", "semi", "quarter", "bottom"):
        return allocate(
            y, dict(annual=12, semi=6, quarter=3, bottom=1)[mode], kind, season, damp, a
        )
    periods = [1, 3, 6, 12]
    S = np.vstack([aggregate(m) for m in periods])
    base = np.concatenate(
        [aggregate(m) @ allocate(y, m, kind, season, damp, a) for m in periods]
    )
    if mode == "lad":
        r = len(base)
        result = linprog(
            np.r_[np.zeros(36), 1 / np.sqrt(S.sum(1))],
            A_ub=np.block([[S, -np.eye(r)], [-S, -np.eye(r)]]),
            b_ub=np.r_[base, -base],
            bounds=(0, None),
            method="highs",
        )
        if not result.success:
            raise ValueError(result.message)
        return result.x[:36]
    # Shrink covariance of one-year prior seasonal differences across all scales.
    A = np.vstack([aggregate(m)[: 12 // m, :12] for m in periods])
    cov = np.cov(A @ np.diff(y.reshape(-1, 12), axis=0).T)
    W = (1 - a) * cov + a * np.diag(np.diag(cov)) + np.eye(len(A))
    from scipy.linalg import block_diag

    order = np.concatenate(
        [
            np.arange(len(A) * 3).reshape(3, -1)[:, i : i + 12 // m].ravel()
            for m, i in zip(periods, [0, 12, 16, 18])
        ]
    )
    weight = block_diag(W, W, W)[np.ix_(order, order)]
    P = np.linalg.solve(weight, S)
    return np.linalg.solve(P.T @ S, P.T @ base)
