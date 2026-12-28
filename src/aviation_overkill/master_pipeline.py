import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from .models import GROUPS, SPACE, config, forecast
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).parent  # on Kaggle the outputs land next to the code
FOLDERS = (
    "checkpoints",
    "reports",
    "submissions",
    "simulations",
    "experiments",
    "backtesting",
    "features",
    "configs",
    "optimization",
    "robustness",
    "ensembles",
    "data_validation",
    "regime_detection",
)


def make_folders(root):
    for folder in FOLDERS:
        (root / folder).mkdir(parents=True, exist_ok=True)


def inputs():
    p = Path("/kaggle/input/competitions/aviation-forecasting-challenge")
    data = pd.read_csv(p / "df_train.csv", parse_dates=["id"]).sort_values("id")
    sample = pd.read_csv(p / "df_sample.csv", parse_dates=["id"])
    assert list(data.columns) == list(sample.columns) and len(data.columns) == 2
    assert len(data) == 216 and len(sample) == 36 and not data.isna().any().any()
    assert pd.DatetimeIndex(pd.concat([data.id, sample.id])).equals(
        pd.date_range("1999-01-01", periods=252, freq="MS")
    )
    y = data.iloc[:, 1].values.astype(float)
    assert np.isfinite(y).all() and (y > 0).all()
    return y, sample


def smoke_test(y):
    import traceback

    failed = []
    for group, methods in GROUPS.items():
        for method in methods:
            c = config(group, method, {k: v[-1] for k, v in SPACE.items()})
            try:
                for origin in (88, 92, 108):
                    pred = forecast(y[:origin], c)
                    assert pred.shape == (36,) and np.isfinite(pred).all()
                print("pass", method, flush=True)
            except Exception:
                failed.append(method)
                traceback.print_exc()
    print("failed methods", failed, flush=True)
    assert not failed


def run(smoke):
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.random.seed(746)
        y, sample = inputs()
        if smoke:
            smoke_test(y)
            return
        from .registry import Registry
        from .search import search

        make_folders(ROOT)
        db = Registry(ROOT, y)
        keys, ref = search(db)
        print("SEARCH COMPLETE", len(keys), flush=True)
        db.db.commit()
        from .tournament import evaluate, report

        try:
            evaluate(db, keys, ref, sample)
        finally:
            report(db)
