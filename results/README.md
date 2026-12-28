# Results

Every result in `README.md` and `NOTES.md` comes from a file here. A test compares them.

| File | What it holds | Real or made up | Rebuild with |
|---|---|---|---|
| `kaggle/public_scores.json` | Public scores of the four submissions, and the older test on three periods | **real**, scores only | read by hand from the Kaggle submission list |
| `kaggle/run_v4.json` | Average errors printed by the full tournament, version 4 | **real**, averages only | copied from the notebook log; a new run needs Kaggle |
| `study/study.json` | Reported and real error on 60 made-up series | made up | `python scripts/study.py --out results/study/study.json` (5 min) |
| `demo/` | Output of the demo | made up | `python scripts/demo.py --out results/demo` (15 s) |

**Origin of the real numbers.** The code inside the private Kaggle notebook (version 4) is identical to commit `b6776af` of this repo; this was checked
file by file. The bugs fixed on 28 December 2026 were still in it.

**What is missing.** The monthly forecasts and the data stay on Kaggle. Private scores are not known until the competition ends.

**Study plan.** The seeds (1000 to 1059) and the number of series were fixed before the first run. The planned measure was the average gain in percent
(reported +15.8%, real −61.0%). A few series with a tiny ETS error dominate that average. The typical ratio was therefore added after the first look, and it is the fairer
number. Both say the same: the reported gain did not hold.
