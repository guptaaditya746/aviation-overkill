"""Can you trust the error that the tournament reports about its own winner? Made-up data only.

For each made-up series the tournament sees 216 months, picks a winner and reports its past error.
Then we open the 36 hidden months, which on Kaggle stay secret, and compare.

Usage: python scripts/study.py            # 60 series, about 5 minutes on 4 CPU cores
"""
import argparse
import contextlib
import io
import json
import multiprocessing
import os
import pathlib
import sys
import tempfile

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aviation_overkill.small import run_small  # noqa: E402
from aviation_overkill.synthetic import make_series, sample_file  # noqa: E402

FIRST_SEED, SERIES = 1000, 60  # fixed before the first run


def one_series(seed):
    past, future = make_series(seed)
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        root = pathlib.Path(folder) / "run"
        r = run_small(past, sample_file(), root)

        def hidden(name):
            forecast = pd.read_csv(root / "submissions" / f"{name}.csv").iloc[:, 1]
            return float(np.abs(forecast - future).mean())

        ranking = pd.read_csv(root / "reports/ranking.csv").set_index("method").mae
        band = pd.read_csv(root / "simulations/limits.csv")
        inside = float(np.mean((future >= band.p10) & (future <= band.p90)))
        return {"seed": seed, "selected": r["selected"], "past_selected": r["mae"], "past_ets": r["ets"],
                "hidden_selected": hidden(r["selected"]), "hidden_ets": hidden("ets"), "coverage_80": inside,
                # one fixed strategy that was not chosen by its score: without luck in the choice, is it better than ETS?
                "past_adaptive": float(ranking["adaptive"]), "hidden_adaptive": hidden("adaptive")}


def interval(values, seed=0):
    """Mean and 95% bootstrap interval. The series are independent, so we can simply draw them again."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(5000, len(values)))].mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"mean": round(float(values.mean()), 1), "low": round(float(low), 1), "high": round(float(high), 1)}


def typical(ratios):
    """Geometric mean of error ratios with its interval. Half as large and twice as large cancel out."""
    logs = np.log(ratios)
    rng = np.random.default_rng(0)
    means = logs[rng.integers(len(logs), size=(5000, len(logs)))].mean(1)
    low, high = np.exp(np.quantile(means, [0.025, 0.975]))
    return {"ratio": round(float(np.exp(logs.mean())), 2), "low": round(float(low), 2), "high": round(float(high), 2)}


def summarise(rows):
    """Compare the winner with ETS: a ratio below 1 and a gain above 0 mean that the winner was better."""
    past = np.array([r["past_selected"] / r["past_ets"] for r in rows])
    hidden = np.array([r["hidden_selected"] / r["hidden_ets"] for r in rows])
    changed = np.array([r["selected"] != "ets" for r in rows])
    return {"series": len(rows), "kept_ets": int((~changed).sum()), "left_ets": int(changed.sum()),
            "better_hidden": int((hidden[changed] < 1).sum()), "worse_hidden": int((hidden[changed] >= 1).sum()),
            "past_ratio": typical(past), "hidden_ratio": typical(hidden),
            "adaptive_past_ratio": typical([r["past_adaptive"] / r["past_ets"] for r in rows]),
            "adaptive_hidden_ratio": typical([r["hidden_adaptive"] / r["hidden_ets"] for r in rows]),
            # The plan was to report the mean gain in percent. A few series with a tiny ETS error dominate it,
            # so the ratio above was added after the first look at the results.
            "mean_past_gain": interval(100 * (1 - past)), "mean_hidden_gain": interval(100 * (1 - hidden)),
            "coverage_80": interval([100 * r["coverage_80"] for r in rows])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", type=int, default=SERIES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="demo_output/study.json")
    args = parser.parse_args()
    with multiprocessing.Pool(args.workers) as pool:
        rows = pool.map(one_series, range(FIRST_SEED, FIRST_SEED + args.series), chunksize=1)
    result = {"warning": "made-up series; says nothing about a real airport", "summary": summarise(rows), "rows": rows}
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
