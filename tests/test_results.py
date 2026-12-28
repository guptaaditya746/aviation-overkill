"""README and NOTES must match the saved numbers, and no competition data may be in the repo."""
import json
import pathlib
import re

import numpy as np
import study

ROOT = pathlib.Path(__file__).resolve().parents[1]
README, NOTES = ((ROOT / name).read_text() for name in ("README.md", "NOTES.md"))
RESULTS = (ROOT / "results/README.md").read_text()
# Decimal numbers that are not results: Python versions.
NOT_RESULTS = {"3.10", "3.12"}


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


RUN, SENT, STUDY, DEMO = (saved(n) for n in ("kaggle/run_v4.json", "kaggle/public_scores.json", "study/study.json",
                                             "demo/demo.json"))


def numbers(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [n for v in value for n in numbers(v)]
    return [value] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


def test_every_decimal_number_in_the_docs_is_a_saved_result():
    summary = {k: DEMO[k] for k in ("past_mae", "hidden_mae")}
    values = [abs(v) for v in numbers([RUN, SENT, STUDY["summary"], summary])]
    allowed = {f"{v:.{d}f}" for v in values for d in (1, 2)} | NOT_RESULTS
    for name, text in (("README", README), ("NOTES", NOTES), ("results/README", RESULTS)):
        text = re.sub(r"https?://\S+", "", text)
        unknown = set(re.findall(r"\d+\.\d+", text)) - allowed
        assert not unknown, (name, unknown)


def test_readme_tables():
    public = [s["public"] for s in SENT["submissions"]]
    board = {row["strategy"]: row["mae"] for row in RUN["board"]}
    assert f"| 1. ETS, the simple model | {RUN['mae_ets']} | {public[0]} |" in README
    assert f"| not in this test | {public[1]} |" in README
    assert f"| {board['simulation_median']} | {public[2]} |" in README
    assert f"| **{RUN['mae_selected']}** | **{public[3]}** |" in README
    s = STUDY["summary"]
    for label, key, mark in (("Reported by the tournament", "past_ratio", ""), ("Real, on the hidden months", "hidden_ratio", "**")):
        r = s[key]
        assert f"| {label} | {mark}{r['ratio']:.2f}{mark} | {r['low']:.2f} to {r['high']:.2f} |" in README


def test_rounded_claims():
    s = STUDY["summary"]
    reported = round(100 * (1 - RUN["mae_selected"] / RUN["mae_ets"]))
    public = round(100 * (1 - SENT["submissions"][3]["public"] / SENT["submissions"][0]["public"]))
    for text in (README, NOTES):
        assert f"{reported}%" in text and f"{public}%" in text
        assert f"{round(-RUN['signed_bias'])} flights per month" in text
    assert f"left ETS {s['left_ets']} times: {s['better_hidden']} times it was better, {s['worse_hidden']} times worse" in README
    assert f"in {s['worse_hidden']} of {s['left_ets']} cases" in NOTES
    assert f"held only {round(s['coverage_80']['mean'])}%" in README
    assert f"an {round(100 * (1 - s['past_ratio']['ratio']))}% lower error" in README
    assert f"a {round(100 * (s['hidden_ratio']['ratio'] - 1))}% higher one" in README
    assert f"held {round(100 * RUN['path_coverage_80'])}% of the months" in NOTES
    assert f"{RUN['failed_fits']} of {RUN['fits']:,} fits failed" in NOTES
    total, share = RUN["total_only"], RUN["share_only"]
    assert f"{total['ets']:.0f} falls to {total['pelt_blend']:.0f}" in NOTES
    assert f"{share['ets']:.0f} to {share['pelt_blend']:.0f}" in NOTES
    board = SENT["public_leaderboard"]
    assert f"rank {board['rank']} of {board['teams']}" in NOTES


def test_the_ten_dates_give_the_reported_average():
    assert abs(np.mean(RUN["by_origin_selected"]) - RUN["mae_selected"]) < 0.01
    assert abs(np.mean(RUN["by_origin_ets"]) - RUN["mae_ets"]) < 0.01
    assert all(a < b for a, b in zip(RUN["by_origin_selected"], RUN["by_origin_ets"]))


def test_study_summary_is_rebuilt_from_its_rows():
    assert study.summarise(STUDY["rows"]) == STUDY["summary"]
    assert [r["seed"] for r in STUDY["rows"]] == list(range(study.FIRST_SEED, study.FIRST_SEED + study.SERIES))


def test_demo_history_is_the_made_up_series():
    from aviation_overkill.synthetic import make_series
    past, future = make_series(DEMO["seed"])
    assert DEMO["history"] == past.tolist() and DEMO["hidden_truth"] == future.tolist()


def test_real_results_hold_averages_only():
    """No list in the Kaggle files is long enough to be the data (216 months) or a forecast (36 months)."""
    def longest(value):
        if isinstance(value, dict):
            value = list(value.values())
        return max([len(value), *map(longest, value)]) if isinstance(value, list) and value else 0
    assert max(longest(RUN), longest(SENT)) < 30
    assert not [p for p in (ROOT / "results").rglob("*") if p.suffix in (".csv", ".npz", ".npy", ".sqlite")]
