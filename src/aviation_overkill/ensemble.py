import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import Ridge
from .features import align_months, state
from .search import rank


def stack(P, T, strength=0.15, robust=False):
    m = P.shape[1]
    prior = np.ones(m) / m
    scale = max(1.0, np.mean(abs(P - T[:, None, :])))

    def objective(w):
        err = np.abs(np.einsum("omh,m->oh", P, w) - T).mean(1)
        return (err.max() if robust else err.mean()) / scale + strength * np.sum(
            (w - prior) ** 2
        )

    result = minimize(
        objective,
        prior,
        bounds=[(0, max(0.4, 1 / m))] * m,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        method="SLSQP",
        options=dict(maxiter=70, ftol=1e-6),
    )
    return result.x if result.success else prior


def gates(y, origins, t, errors):
    states = np.array([state(y[:o]) for o in origins])
    mu = states.mean(0)
    sd = states.std(0) + 1e-6
    Z = (states - mu) / sd
    q = (state(y[:t]) - mu) / sd
    scale = errors.mean() + 1e-6
    predicted = Ridge(alpha=40).fit(Z, errors).predict(q[None])[0]
    dist = np.mean((Z - q) ** 2, axis=1)
    similar = np.average(errors, axis=0, weights=0.2 + np.exp(-dist))
    # A two-state rule based on recent growth, using a pooled fallback.
    same = (states[:, 0] >= np.median(states[:, 0])) == (
        state(y[:t])[0] >= np.median(states[:, 0])
    )
    rule = np.average(errors, axis=0, weights=1 + same * 2)
    return {
        k: softmax(-v / scale * 4)
        for k, v in zip(
            ["ridge_gate", "neighbor", "regime_gate"], [predicted, similar, rule]
        )
    }


def diverse(P, T, scores, ref, size=10):
    v = (P - T[:, None, :]).transpose(1, 0, 2).reshape(P.shape[1], -1)
    corr = np.nan_to_num(np.corrcoef(v))
    chosen = [ref]
    for threshold in (0.90, 0.97, 0.995, 1.01):
        for i in np.argsort(scores):
            if len(chosen) >= size:
                break
            if i not in chosen and np.max(corr[i, chosen]) < threshold:
                chosen.append(int(i))
    return chosen, corr


def correction(P, T, X):
    # All responses are errors of genuine multi-step forecasts.
    E = T - P
    base = np.median(E, 0)
    h = np.arange(36) / 12
    D = np.c_[np.ones(36), h, np.sin(2 * np.pi * h), np.cos(2 * np.pi * h)]
    out = {
        "ridge_error": X
        + D
        @ Ridge(alpha=30, fit_intercept=False)
        .fit(np.tile(D, (len(T), 1)), E.ravel())
        .coef_,
        "shrink_error": X + base * len(T) / (len(T) + 15),
    }
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF

    gp = GaussianProcessRegressor(RBF(0.6), alpha=4, optimizer=None, normalize_y=True)
    out["gp_error"] = X + 0.35 * gp.fit(h[:, None], base).predict(h[:, None])
    from sklearn.ensemble import ExtraTreesRegressor

    A = np.vstack([np.c_[D, p] for p in P])
    tree = ExtraTreesRegressor(
        n_estimators=20, min_samples_leaf=30, random_state=746, n_jobs=1
    )
    out["tree_error"] = X + 0.3 * tree.fit(A, E.ravel()).predict(np.c_[D, X])
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    residual = np.median(E, 0)
    try:
        ar = SARIMAX(residual, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12)).fit(
            disp=False, maxiter=25
        )
        out["sarima_error"] = X + 0.3 * ar.forecast(36)
    except np.linalg.LinAlgError:  # no solution: keep the uncorrected forecast
        out["sarima_error"] = X.copy()
    return out


def factory(y, origins, t, P, T, X, configs, ref):
    scores = rank(P, T, ref)
    chosen, corr = diverse(P, T, scores, ref)
    Z = P[:, chosen]
    F = X[chosen]
    loss = abs(Z - T[:, None]).mean(2)
    typical = loss.mean(0)
    m = len(chosen)
    sorted_f = np.sort(F, axis=0)
    methods = dict(
        ets=X[ref],
        winner=X[scores.argmin()],
        mean=F.mean(0),
        median=np.median(F, 0),
        trimmed=sorted_f[1:-1].mean(0),
        winsor=np.clip(F, sorted_f[1], sorted_f[-2]).mean(0),
        inverse=np.average(F, axis=0, weights=1 / (typical + 0.01)),
    )
    weights = gates(y, origins, t, loss)
    weights["stack"] = stack(Z, T)
    weights["minimax"] = stack(Z, T, 0.3, True)
    weights["bayes"] = softmax(-loss.sum(0) / max(loss.mean(), 1))
    weights["exponential"] = softmax(-typical / max(typical.mean(), 1) * 4)
    for name, w in weights.items():
        methods[name] = w @ F
    # The season specialist needs the same calendar month at every past origin.
    for chunks, name, Zb, Tb in [
        (np.split(np.arange(36), 3), "year", Z, T),
        (
            [np.arange(i, 36, 12) for i in range(12)],
            "season",
            align_months(Z, origins, t),
            align_months(T, origins, t),
        ),
    ]:
        v = np.zeros(36)
        for block in chunks:
            w = stack(Zb[:, :, block], Tb[:, block], 0.6)
            v[block] = (0.5 * w + 0.5 * weights["stack"]) @ F[:, block]
        methods[name] = v
    # Draw a fixed library of sparse blends and evaluate a regularized shortlist.
    rng = np.random.default_rng(746)
    W = rng.dirichlet(np.ones(m), size=384)
    W[W < np.partition(W, -min(4, m), axis=1)[:, -min(4, m), None]] = 0
    W /= W.sum(1, keepdims=True)
    VP = np.einsum("dm,omh->odh", W, Z)
    risk = abs(VP - T[:, None]).mean(2)
    utility = (
        0.7 * risk.mean(0) + 0.2 * risk.max(0) + 0.1 * typical.mean() * np.sum(W * W, 1)
    )
    frontier = np.array(
        [
            i
            for i in range(len(W))
            if not np.any(
                (risk.mean(0) < risk.mean(0)[i]) & (risk.max(0) < risk.max(0)[i])
            )
        ]
    )
    best = utility.argsort()[:10]
    methods["sparse"] = W[best].mean(0) @ F
    methods["pareto"] = W[frontier].mean(0) @ F
    methods["jackknife"] = np.mean(
        [stack(np.delete(Z, i, 0), np.delete(T, i, 0)) @ F for i in range(len(origins))], 0
    )
    grouped = []
    for group in sorted({c["group"] for c in configs}):
        ids = [i for i, c in enumerate(configs) if c["group"] == group]
        if ids:
            grouped.append(sorted(ids, key=lambda i: scores[i])[:3])
    layer = np.stack([P[:, ids].mean(1) for ids in grouped], 1)
    methods["two_level"] = stack(layer, T, 0.5) @ np.array(
        [X[ids].mean(0) for ids in grouped]
    )
    for key, ids in [
        ("window", np.array([c.get("window", 216) for c in configs]) // 72),
        ("resolution", np.array([c["group"] == "hierarchy" for c in configs], int)),
    ]:
        methods[key] = np.mean(
            [
                X[np.where(ids == j)[0][scores[ids == j].argmin()]]
                for j in np.unique(ids)
            ],
            0,
        )
    methods["no_gate"] = 0.5 * (methods["stack"] + methods["median"])
    methods["adaptive"] = (
        0.5 * methods["no_gate"] + 0.25 * methods["year"] + 0.25 * methods["ridge_gate"]
    )
    for family, err in [
        ("structural", "sarima_error"),
        ("hierarchy", "ridge_error"),
        ("bench", "gp_error"),
        ("regression", "tree_error"),
        ("gaussian", "shrink_error"),
    ]:
        ix = [i for i, c in enumerate(configs) if c["group"] == family]
        if ix:
            i = ref if family == "bench" else min(ix, key=lambda i: scores[i])
            methods[family + "_" + err] = correction(P[:, i], T, X[i])[err]
    return methods, dict(
        chosen=chosen,
        weights=weights,
        correlation=corr,
        blend_trials=len(W),
        best_blends=W[best],
        scores=scores,
    )
