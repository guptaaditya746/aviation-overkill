import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.feature_selection import f_regression
from .features import feature_row

HORIZON_COLUMN = -104  # where feature_row stores "h", counted from the end


def neural(X, Y, c):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(c["seed"])
    dim = X.shape[1]
    width = 8 + 4 * c["k"]
    out = Y.shape[1]

    class Backcast(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(dim, width), nn.ReLU(), nn.Linear(width, dim + out)
                    )
                    for _ in range(2)
                ]
            )

        def forward(self, x):
            pred = 0
            for block in self.blocks:
                pair = block(x)
                x = x - pair[:, :dim]
                pred = pred + pair[:, dim:]
            return pred

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(1, width, batch_first=True)
            self.head = nn.Linear(width, out)

        def forward(self, x):
            return self.head(self.gru(x.unsqueeze(-1))[0][:, -1])

    model = {
        "mlp": lambda: nn.Sequential(
            nn.Linear(dim, width), nn.Tanh(), nn.Linear(width, out)
        ),
        "nbeats": Backcast,
        "gru": Recurrent,
    }[c["method"]]()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01 * c["alpha"])
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    for _ in range(45):
        opt.zero_grad()
        loss = nn.functional.l1_loss(model(xt), yt)
        loss.backward()
        opt.step()

    def predict(z):
        with torch.no_grad():
            return model(torch.tensor(z, dtype=torch.float32)).numpy()

    return predict


def estimator(c):
    m = c["method"]
    params = dict(
        n_estimators=36, max_depth=2 + c["k"] % 4, random_state=c["seed"], n_jobs=1
    )
    if m == "extra":
        return ExtraTreesRegressor(**params, min_samples_leaf=3, max_features=0.6)
    if m == "cat":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=45,
            depth=params["max_depth"],
            loss_function="MAE",
            random_seed=c["seed"],
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
        )
    if m == "lgb":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            **params, objective="mae", verbosity=-1, min_child_samples=5
        )
    if m == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(**params, objective="reg:absoluteerror")
    return Ridge(alpha=100 * c["alpha"])


def learning(x, c):
    strategy = c.get("strategy", "multi")
    if c["method"] in ("mlp", "gru", "nbeats"):
        strategy = "multi"
    if strategy == "multi" and c["method"] in ("lgb", "cat", "xgb"):
        strategy = "pooled"
    if len(x) < 78:
        return np.tile(x[-12:], 3)
    # Learn departures from a seasonal reference at each historical forecast date.
    hlist = {
        "recursive": [1],
        "hybrid": [1, 4, 8, 12],
        "pooled": [1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36],
        "multi": [1],
        "direct": [1, 12, 24, 36],
    }[strategy]
    result = []
    for group in [[h] for h in hlist] if strategy == "direct" else [hlist]:
        rows = []
        labels = []
        for i in range(36, len(x), 3):
            for h in group:
                size = 36 if strategy == "multi" else 1
                if i + h - 1 + size > len(x):
                    continue
                rows.append(feature_row(tuple(x[:i]), h, c["offset"]))
                ref = np.tile(x[i - 12 : i], 3)[h - 1 : h - 1 + size]
                labels.append(
                    (x[i + h - 1 : i + h - 1 + size] - ref) / (x[i - 12 : i].mean() + 1)
                )
        X, Y = np.array(rows), np.array(labels)
        if c["method"] == "gru":
            keep = np.arange(35, -1, -1)
        else:
            scores = f_regression(X, Y.mean(1))[0]
            keep = np.unique(
                np.r_[
                    scores.argsort()[-(8 + c["k"] * 4) :],
                    np.arange(X.shape[1] - 1, X.shape[1]),
                    X.shape[1] + HORIZON_COLUMN,
                ]
            )
        mu = X[:, keep].mean(0)
        sigma = X[:, keep].std(0) + 1e-6
        X = (X[:, keep] - mu) / sigma
        if c["method"] in ("mlp", "gru", "nbeats"):
            predict = neural(X, Y, c)
        else:
            predict = estimator(c).fit(X, Y.ravel() if Y.shape[1] == 1 else Y).predict

        def issue(z, steps):
            z = np.asarray(z)
            F = np.array([feature_row(tuple(z), h, c["offset"]) for h in steps])
            return np.asarray(
                predict(np.clip((F[:, keep] - mu) / sigma, -6, 6))
            ).ravel() * (z[-12:].mean() + 1)

        if strategy in ("recursive", "hybrid"):
            z = list(x)
            for _ in range(36):
                next_value = z[-12] + issue(z, [1])[0]
                if strategy == "hybrid":
                    next_value = 0.5 * next_value + 0.5 * (
                        z[-12] + issue(z, [12])[0] / 12
                    )
                z.append(max(next_value, 0))
            return np.array(z[-36:])
        if strategy == "multi":
            return np.tile(x[-12:], 3) + issue(x, [1])
        if strategy == "pooled":
            return np.tile(x[-12:], 3) + issue(x, range(1, 37))
        result.append(issue(x, group)[0])
    return np.tile(x[-12:], 3) + np.interp(np.arange(1, 37), hlist, result)
