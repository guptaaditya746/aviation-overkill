"""The whole tournament on MADE-UP monthly traffic: data, search, test over time, winner, hidden truth. CPU only.

Usage:
  python scripts/demo.py                # about 15 seconds; writes demo.json and demo.png to demo_output/
  python scripts/demo.py --cutoff 150   # which past test dates may be used at month 150? (instant)

The numbers say nothing about a real airport.
"""
import argparse
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aviation_overkill.audit import verify  # noqa: E402
from aviation_overkill.small import run_small  # noqa: E402
from aviation_overkill.synthetic import make_series, sample_file  # noqa: E402
from aviation_overkill.tournament import mature  # noqa: E402

SEED = 0  # the first seed we tried
ORIGINS = list(range(84, 181, 4))


def explain_cutoff(t):
    """The no-leak rule in words."""
    allowed = mature(ORIGINS, t)
    blocked = [o for o in ORIGINS if o < t and o not in allowed]
    lines = [f"You stand at month {t}. Everything after it is unknown.",
             f"Allowed test dates: {allowed[0]} to {allowed[-1]} ({len(allowed)} dates)." if allowed else
             "Allowed test dates: none yet."]
    if blocked:
        lines.append(f"First blocked date: {blocked[0]}. Its 36 months end at month {blocked[0] + 36}, after {t}.")
    return "\n".join(lines)


def run(seed=SEED, **small):
    past, future = make_series(seed)
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        sample = sample_file()
        sample.to_csv(folder / "sample.csv", index=False)
        with contextlib.redirect_stdout(io.StringIO()):  # hide the long progress log
            r = run_small(past, sample, folder / "run", **small)
            verify(folder / "run", folder / "sample.csv", r["tried"])  # second look at the saved files
        final = {name: pd.read_csv(folder / "run/submissions" / f"{name}.csv").iloc[:, 1].tolist()
                 for name in dict.fromkeys([r["selected"], "ets"])}
        band = pd.read_csv(folder / "run/simulations/limits.csv")
        with np.load(folder / "run/backtesting/oof.npz") as saved:
            errors = np.abs(saved["predictions"] - saved["truth"][:, None]).mean(-1)
            names = saved["methods"].tolist()
    by_date = {name: errors[:, names.index(name)].round(1).tolist() for name in final}
    hidden = {name: round(float(np.abs(np.array(f) - future).mean()), 1) for name, f in final.items()}
    return {"warning": "made-up data; says nothing about a real airport", "seed": seed, "settings_tried": r["tried"],
            "strategies": r["methods"], "qualified": r["qualified"], "selected": r["selected"], "origins": r["origins"],
            "past_mae": {name: round(float(errors[:, names.index(name)].mean()), 1) for name in final},
            "past_by_date": by_date,
            "hidden_mae": hidden, "audit": "passed", "seconds": round(r["seconds"], 1),
            "history": past.tolist(), "hidden_truth": future.tolist(),
            "forecast": {k: np.round(v, 1).tolist() for k, v in final.items()},
            "p10": band.p10.round(1).tolist(), "p90": band.p90.round(1).tolist()}


def draw(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figure_style import BLUE, GREY, ORANGE, finish

    name = r["selected"]
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1, 0.8]})
    left, middle, right = axes
    months, ahead = np.arange(1, 217), np.arange(217, 253)
    left.plot(months[96:], r["history"][96:], color=GREY, lw=1.5, label="history the tournament sees")
    left.plot(ahead, r["hidden_truth"], color="black", lw=2, label="hidden truth")
    left.fill_between(ahead, r["p10"], r["p90"], color=ORANGE, alpha=0.18, lw=0, label="80% range of simulated paths")
    left.plot(ahead, r["forecast"]["ets"], color=BLUE, lw=1.8, ls="--", label="ETS, the simple model")
    left.plot(ahead, r["forecast"][name], color=ORANGE, lw=1.8, label=f"winner: {name}")
    left.axvline(216.5, color="#666666", lw=1)
    low, high = left.get_ylim()
    left.set_ylim(low, high + 0.35 * (high - low))
    left.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    left.set(title="1. The forecast for 36 hidden months", xlabel="month number", ylabel="flights per month")
    middle.plot(r["origins"], r["past_by_date"]["ets"], color=BLUE, marker="s", ls="--", lw=1.8, label="ETS")
    middle.plot(r["origins"], r["past_by_date"][name], color=ORANGE, marker="o", lw=1.8, label="winner")
    middle.set_ylim(0, 1.25 * max(map(max, r["past_by_date"].values())))
    middle.legend(fontsize=9, frameon=False)
    middle.set(title="2. Error at ten past dates", xlabel="forecast made at month", ylabel="mean absolute error")
    for shift, key, colour, label in ((-0.2, "ets", BLUE, "ETS"), (0.2, name, ORANGE, "winner")):
        bars = right.bar(np.arange(2) + shift, [r["past_mae"][key], r["hidden_mae"][key]], 0.38, color=colour, label=label)
        right.bar_label(bars, fmt="%.0f", padding=2)
    right.set_ylim(0, 1.25 * max(*r["past_mae"].values(), *r["hidden_mae"].values()))
    right.set_xticks([0, 1], ["ten past dates", "hidden months"])
    right.legend(fontsize=9, frameon=False, loc="upper left")
    right.set(title="3. Reported error and real error", ylabel="mean absolute error")
    finish(figure, path, f"MADE-UP data, seed {r['seed']}. {r['settings_tried']} settings, {r['strategies']} strategies. "
                         "Not a real airport.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cutoff", type=int, help="explain the no-leak rule for this month")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default="demo_output")
    args = parser.parse_args()
    if args.cutoff is not None:
        print(explain_cutoff(args.cutoff))
        return
    print("MADE-UP DATA. Searching models and testing them at ten past dates ...", flush=True)
    r = run(args.seed)
    print(f"Tried {r['settings_tried']} settings and {r['strategies']} ways to combine them. Winner: {r['selected']}\n")
    print(f"{'mean absolute error':<24}{'ETS':>8}{'winner':>9}")
    for label, key in (("ten past dates", "past_mae"), ("36 hidden months", "hidden_mae")):
        print(f"{label:<24}{r[key]['ets']:>8.1f}{r[key][r['selected']]:>9.1f}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "demo.json").write_text(json.dumps(r) + "\n")
    draw(r, out / "demo.png")
    print(f"\nSecond check of the saved files: {r['audit']}. {r['seconds']} s. Wrote {out / 'demo.json'} and {out / 'demo.png'}")


if __name__ == "__main__":
    main()
