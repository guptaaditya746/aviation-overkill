import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks
from scipy.stats import theilslopes
from scipy.special import inv_boxcox, boxcox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import STL, MSTL
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from sklearn.linear_model import HuberRegressor, ElasticNet, Lasso, QuantileRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ExpSineSquared, DotProduct
from .features import regimes, design
from .hierarchy import extrapolate


def transform(x, scale):
    if scale == "log":
        return np.log1p(x), np.expm1
    if scale == "sqrt":
        return np.sqrt(x), lambda z: np.maximum(z, 0) ** 2
    if scale == "box":
        return boxcox(
            x + 1, 0.25
        ), lambda z: inv_boxcox(np.maximum(-3.999, z), 0.25) - 1
    return x, lambda z: z


def ridge(X, y, a, w=None):
    if w is None:
        w = np.ones(len(y))
    Xt = X.T * w
    return np.linalg.solve(Xt @ X + np.eye(X.shape[1]) * a, Xt @ y)


def regression(x, c):
    n = len(x)
    t = np.arange(-n + 1, 37)
    h = t.clip(0)
    z = t - h + np.cumsum(np.where(h > 0, c["damp"] ** (h - 1), 0))
    method = c["method"]
    if method == "pooled":
        m = np.eye(12)[(t + n - 1) % 12]
        X = np.c_[m, z / 12, m * z[:, None] / 12]
    else:
        X = design(t, c["k"], c["dynamic"], False)
        X[:, 1] = z / 12
        if c["calendar"]:
            from .features import calendar

            cat = calendar(252)[t + c["offset"] + n - 1]
            X = np.c_[X, cat - cat[:n].mean(0)]
        if method in ("hinge", "spline"):
            knots = np.linspace(-n + 12, -12, c["breaks"] + 2)[1:-1]
            for knot in knots:
                X = np.c_[X, np.maximum(0, (z - knot) / 12)]
            if method == "spline" and len(knots):
                from patsy import cr

                # Fixed natural spline knots and training bounds.
                X = np.c_[X, cr(z, knots=knots, lower_bound=1 - n, upper_bound=0)]
    w = c["decay"] ** np.arange(n - 1, -1, -1)
    if method == "regime":
        b = regimes(x)
        cut = max(b["pelt"] or [0])
        w[: max(0, n - 3 * (b["n"] - cut) - 12)] *= 0.15
    a = c["alpha"]
    center = np.average(x, weights=w)
    sd = x.std() + 1e-8
    u = (x - center) / sd
    if method in ("huber", "lasso", "elastic", "quantile"):
        alg = {
            "huber": HuberRegressor(alpha=a, max_iter=150),
            "lasso": Lasso(alpha=a * 0.01),
            "elastic": ElasticNet(alpha=a * 0.01, l1_ratio=0.4),
            "quantile": QuantileRegressor(alpha=a * 0.001, solver="highs"),
        }[method]
        return center + sd * alg.fit(X[:n], u, sample_weight=w).predict(X[n:])
    beta = ridge(X[:n], u, a, w)
    out = X[n:] @ beta
    resid = u - X[:n] @ beta
    if method == "ar":
        lags = [1, 2, 12]
        hist = list(resid)
        mat = np.array([[resid[i - j] for j in lags] for i in range(12, n)])
        coef = ridge(mat, resid[12:], a)
        for i in range(36):
            hist.append(np.clip(np.dot(coef, [hist[-lag] for lag in lags]), -2, 2))
        out += hist[-36:]
    if method == "sarimax":
        out += (
            SARIMAX(resid, order=(1, 0, 0), seasonal_order=(0, 0, 1, 12))
            .fit(disp=False, maxiter=30)
            .forecast(36)
        )
    return center + sd * out


def structural(x, c):
    method = c["method"]
    if method == "ets":
        damp = c["damp"] < 1
        return (
            ExponentialSmoothing(
                x,
                trend="add",
                damped_trend=damp,
                seasonal=c["season"],
                seasonal_periods=12,
                initialization_method="estimated",
            )
            .fit(damping_trend=c["damp"] if damp else None)
            .forecast(36)
        )
    if method in ("arima", "sarima"):
        season = (1, 1, 0, 12) if method == "sarima" else (0, 0, 0, 0)
        return (
            SARIMAX(x, order=(c["k"] % 3, 1, 1), seasonal_order=season, trend="c")
            .fit(disp=False, maxiter=40)
            .forecast(36)
        )
    if method == "ucm":
        return (
            UnobservedComponents(
                x,
                level="local linear trend",
                seasonal=12,
                stochastic_seasonal=c["dynamic"],
            )
            .fit(disp=False, maxiter=60)
            .forecast(36)
        )
    # Discounted dynamic linear model with optional Student-t observation reweighting.
    F = design(np.arange(len(x) + 36), c["k"])
    dim = F.shape[1]
    P = np.eye(dim) * 1e3
    beta = np.zeros(dim)
    noise = max(np.var(np.diff(x)), 1e-6)
    for row, y in zip(F, x):
        P = P / max(0.85, c["decay"])
        v = P @ row
        err = y - row @ beta
        r = noise
        if method == "student":
            r *= (4 + err**2 / (noise + row @ v)) / 5
        gain = v / (r + row @ v)
        beta += gain * err
        P -= np.outer(gain, v)
    return F[-36:] @ beta


def gaussian(x, c):
    t = np.arange(len(x) + 36)[:, None] / 12
    trend = DotProduct(1.0) + RBF(c["k"])
    periodic = ExpSineSquared(0.8, 1.0)
    kernel = trend + periodic * (1.0 + RBF(3.0))
    if c["method"] == "gp_break":
        b = regimes(x)
        cut = len(x) - 3 * (b["n"] - max(b["pelt"] or [0]))
        t = np.c_[t, np.maximum(t - cut / 12, 0)]
        kernel = DotProduct(1.0) + RBF([3.0, 1.0]) + RBF([0.3, 1e4])
    gp = GaussianProcessRegressor(
        kernel, alpha=c["alpha"], optimizer=None, normalize_y=True
    )
    return gp.fit(t[:-36], x).predict(t[-36:])


def component(x, c):
    m = c["method"]
    if m in ("stl", "mstl"):
        fit = (
            STL(x, period=12, robust=True).fit()
            if m == "stl"
            else MSTL(x, periods=(6, 12)).fit()
        )
        return x - np.asarray(fit.trend)
    if m == "ssa":
        A = np.lib.stride_tricks.sliding_window_view(x, 24)
        u, s, v = np.linalg.svd(A, full_matrices=False)
        # The first component is the trend. Each yearly wave needs a pair of components.
        r = 2 * c["k"] + 1
        low = (u[:, 1:r] * s[1:r]) @ v[1:r]
        return np.sum(
            [np.pad(row, (i, len(x) - 24 - i)) for i, row in enumerate(low)], 0
        ) / np.convolve(np.ones(len(A)), np.ones(24))
    if m == "wavelet":
        import pywt

        coeff = pywt.wavedec(x, "db2", level=3)
        coeff[0] *= 0
        return pywt.waverec(coeff, "db2")[: len(x)]
    if m == "emd":
        rem = x.copy()
        for _ in range(2):
            wave = rem.copy()
            for _ in range(5):
                env = []
                for sign in (-1, 1):
                    idx = np.r_[0, find_peaks(sign * wave)[0], len(x) - 1]
                    env.append(
                        CubicSpline(idx, wave[idx], bc_type="natural")(
                            np.arange(len(x))
                        )
                    )
                wave -= np.mean(env, 0)
            rem -= wave
        return x - rem
    raise KeyError(m)


def trend_model(x, c):
    years = x.reshape(-1, 12)
    means = years.mean(1)
    m = c["method"]
    if m in ("stl", "mstl", "ssa", "wavelet", "emd"):
        v = component(x, c)
        return np.tile(v[-12:], 3) + extrapolate(
            x - v, 36, c["growth"], c["damp"] ** (1 / 12)
        )
    seasonal = (years - means[:, None]).mean(0)
    if m == "theil":
        return (
            means[-1]
            + theilslopes(means)[0] * np.arange(1, 4).repeat(12)
            + np.tile(seasonal, 3)
        )
    if m in ("markov", "hmm"):
        g = np.diff(np.convolve(x, np.ones(12), "valid")) / 12
        if m == "markov":
            model = MarkovRegression(g, k_regimes=2, trend="c", switching_variance=True)
            fit = model.fit(disp=False, maxiter=60)
            trans = fit.regime_transition[:, :, 0].T
            prob = fit.filtered_marginal_probabilities[-1]
            rates = fit.params[2:4]
        else:
            rates = np.quantile(g, [0.25, 0.75])
            trans = np.array([[0.9, 0.1], [0.1, 0.9]])
            var = g.var() + 1e-6
            for _ in range(10):
                prob = np.ones(2) / 2
                filtered = []
                density = np.exp(-0.5 * (g[:, None] - rates) ** 2 / var) + 1e-9
                for d in density:
                    prob = (prob @ trans) * d
                    prob /= prob.sum()
                    filtered.append(prob)
                gamma = np.array(filtered)
                counts = np.ones((2, 2))
                for i in range(len(g) - 2, -1, -1):
                    pair = (
                        filtered[i][:, None]
                        * trans
                        * (gamma[i + 1] / (filtered[i] @ trans))
                    )
                    counts += pair
                    gamma[i] = pair.sum(1)
                rates = gamma.T @ g / gamma.sum(0)
                trans = counts / counts.sum(1, keepdims=True)
        trend = []
        for _ in range(36):
            prob = prob @ trans
            trend.append(prob @ rates)
        return np.tile(x[-12:], 3) + np.repeat(
            np.cumsum(np.reshape(trend, (3, 12)).sum(1)), 12
        )
    b = regimes(x)
    j = max(3, int(np.ceil((b["n"] - max(b[m] or [0])) / 4)))
    return extrapolate(means[-j:], 3, c["growth"], c["damp"]).repeat(12) + np.tile(
        seasonal, 3
    )
