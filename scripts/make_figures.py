"""Draw every chart in docs/figures/ from the saved files in results/. Usage: python scripts/make_figures.py"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from figure_style import BLUE, GREEN, GREY, ORANGE, finish  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def kaggle_results():
    run, sent = load("kaggle/run_v4.json"), load("kaggle/public_scores.json")["submissions"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    left.plot(run["outer_origins"], run["by_origin_ets"], color=BLUE, marker="s", ls="--", lw=2, label="ETS, the simple model")
    left.plot(run["outer_origins"], run["by_origin_selected"], color=ORANGE, marker="o", lw=2, label="tournament winner")
    left.set_ylim(0, 520)
    left.set_xticks(run["outer_origins"])
    left.legend(frameon=False, fontsize=10)
    left.set(title="Past tests: lower error at all ten dates", xlabel="forecast made at month (each covers the next 36 months)",
             ylabel="mean absolute error (flights per month)")
    names = ["1. ETS", "2. Monthly trend\n(ridge)", "3. Tournament:\nmedian of paths", "4. Tournament:\nchange-point blend"]
    bars = right.bar(range(4), [s["public"] for s in sent], color=[BLUE, BLUE, ORANGE, ORANGE], width=0.62)
    right.bar_label(bars, fmt="%.1f", padding=3)
    right.set_xticks(range(4), names, fontsize=9)
    right.set_ylim(0, 290)
    right.set(title="Kaggle public score of the four submissions", ylabel="mean absolute error, lower is better")
    finish(figure, FIGURES / "kaggle_results.png",
           "Real runs. The ten test periods overlap. Public scores of 28 Dec 2026; the competition is still open, so nothing is final.")


def where_error():
    run = load("kaggle/run_v4.json")
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    for shift, key, colour, label in ((-0.2, "ets", BLUE, "ETS"), (0.2, run["selected"], ORANGE, "tournament winner")):
        a = left.bar(np.arange(3) + shift, run["by_year"][key], 0.38, color=colour, label=label)
        b = right.bar(np.arange(2) + shift, [run["total_only"][key], run["share_only"][key]], 0.38, color=colour, label=label)
        left.bar_label(a, fmt="%.0f", padding=2)
        right.bar_label(b, fmt="%.0f", padding=2)
    left.set_xticks(range(3), ["year 1", "year 2", "year 3"])
    left.set_ylim(0, 450)
    right.set_ylim(0, 270)
    left.set(title="The error grows with the distance", ylabel="mean absolute error")
    right.set_xticks(range(2), ["only the yearly total\nis forecast", "only the monthly pattern\nis forecast"])
    right.set(title="Which part goes wrong?", ylabel="mean absolute error")
    left.legend(frameon=False)
    finish(figure, FIGURES / "where_error.png", "Real Kaggle run, version 4, ten overlapping past dates. "
                                                "On the right, the other part is replaced by the truth.")


def overlap():
    figure, axis = plt.subplots(figsize=(10, 4.2))
    origins = load("kaggle/run_v4.json")["outer_origins"]
    for i, o in enumerate(origins):
        ends = i in (0, len(origins) - 1)
        axis.barh(i, 36, left=o, color=GREEN if ends else GREY, alpha=1 if ends else 0.45, height=0.7)
    axis.set_yticks(range(len(origins)), [f"date {o}" for o in origins])
    axis.invert_yaxis()
    axis.set_xlim(140, 220)
    axis.set(title="Ten test periods, but only the first and the last do not overlap (green)", xlabel="month number")
    finish(figure, FIGURES / "overlap.png", "Drawn from the test dates of the pipeline. Each bar covers the 36 months after one date.")


def study():
    data = load("study/study.json")
    rows, s = data["rows"], data["summary"]
    past = np.array([r["past_selected"] / r["past_ets"] for r in rows])
    hidden = np.array([r["hidden_selected"] / r["hidden_ets"] for r in rows])
    kept = np.array([r["selected"] == "ets" for r in rows])
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})
    left.scatter(past[~kept], hidden[~kept], color=ORANGE, s=36, alpha=0.8, lw=0,
                 label=f"another winner: {s['worse_hidden']} worse, {s['better_hidden']} better than ETS")
    left.scatter(past[kept], hidden[kept], color=BLUE, s=36, marker="s", lw=0, label=f"kept ETS ({s['kept_ets']} series, one point)")
    left.legend(frameon=False, fontsize=9, loc="upper right")
    left.set(title="One point = one made-up series", xlabel="reported: past error of the winner / past error of ETS",
             ylabel="real: hidden error of the winner / of ETS")
    for i, (key, colour) in enumerate((("past_ratio", GREY), ("hidden_ratio", ORANGE))):
        v = s[key]
        right.errorbar(i, v["ratio"], yerr=[[v["ratio"] - v["low"]], [v["high"] - v["ratio"]]], fmt="o", color=colour, ms=9,
                       lw=2.5, capsize=5)
        right.annotate(f"{v['ratio']:.2f}", (i, v["ratio"]), xytext=(13, -4), textcoords="offset points", fontsize=12)
    right.set_xlim(-0.5, 1.6)
    right.set_xticks([0, 1], ["reported by\nthe tournament", "real, on\nhidden months"])
    right.set(title="Typical error ratio, 95% interval", ylabel="error of the winner / error of ETS")
    for axis, ticks in ((left, [0.5, 1, 2, 5, 10]), (right, [0.7, 0.8, 1, 1.2, 1.5])):
        axis.set_yscale("log")
        axis.set_yticks(ticks, [f"{t:g}" for t in ticks])
        axis.minorticks_off()
        axis.axhline(1, color="#666666", lw=1)
    right.set_ylim(0.65, 1.7)
    finish(figure, FIGURES / "study.png", f"MADE-UP series ({len(rows)}), small tournament, 100 settings. Below 1 = better than ETS. "
                                          "Bootstrap over independent series.")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    for chart in (kaggle_results, where_error, overlap, study):
        chart()
    print("wrote", FIGURES)
