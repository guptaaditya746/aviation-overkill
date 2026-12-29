<h1 align="center">Aviation Overkill</h1>

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

<p align="center"><i>Does a huge model tournament forecast monthly flights better than one simple model, and can we trust its own score?</i></p>

<p align="center"><a href="https://www.kaggle.com/competitions/aviation-forecasting-challenge"><img alt="Kaggle: Aviation Forecasting Challenge" src="https://img.shields.io/badge/Kaggle-Aviation%20Forecasting-20beff"></a> <img alt="status: competition open until 30 Dec 2026" src="https://img.shields.io/badge/status-competition%20open-f2a900"> <a href="https://github.com/guptaaditya746/aviation-overkill/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/guptaaditya746/aviation-overkill/actions/workflows/ci.yml/badge.svg"></a> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/kaggle_results.png" alt="Error of the tournament winner and of ETS at ten past dates, and the public scores of four submissions" width="100%"></p>

**TL;DR.** The task: 18 years of monthly flight counts, forecast the next 36 months. The tournament tried 2,000 settings of 62 methods.
Its winner reported a 44% lower error than ETS, a simple standard model. On Kaggle's public score it was 22% lower (182.7 against 235.5).
So it helped, but by about half as much as it claimed. On made-up series, a small version of the same tournament
was usually **worse** than ETS. **A tournament that picks its own winner is too optimistic.**

**Preparing for an interview?** Read [NOTES.md](NOTES.md): every idea with a picture, results, failures, questions with answers.

## Results

### On Kaggle (real data)

The score is the mean absolute error (MAE) in flights per month. Lower is better.

| Submission | Error in past tests | Kaggle public score |
| :-- | --: | --: |
| 1. ETS, the simple model | 278.79 | 235.51 |
| 2. Month-specific trend (ridge) | not in this test | 251.19 |
| 3. Tournament: median of simulated paths | 178.18 | 193.23 |
| 4. Tournament: adaptive blend + recent growth (winner) | **156.36** | **182.71** |

<sub>Past tests: average over ten dates, each followed by 36 months ([log of version 4](results/kaggle/run_v4.json); submission 3 was made by version 3). Public scores:
[submission list](results/kaggle/public_scores.json), 28 December 2026. The competition is open until 30 December 2026, 23:00. The private score, which decides
the ranking, is not known. **Nothing here is a final result.**</sub>

**Why no interval?** The ten test periods overlap. Only the first and the last share no month, so there are about two independent tests.
An interval from two tests would only look exact. The winner had the lower error at all ten dates, but the same ten dates also chose it.

- **The gain comes from the yearly level.** With perfect monthly patterns, ETS still has an error of 240 and the winner 109 ([chart](docs/figures/where_error.png)).
- **The forecasts are too low:** 83 flights per month on average in the past tests.
- **Three past periods were too few.** They preferred model 2 over ETS (246.92 against 302.46). Kaggle's public score showed the opposite.

### Can we trust the tournament's own score? (made-up data)

On Kaggle we have one series and cannot repeat the test. So I made 60 series, ran a small tournament on each, and then opened 36 hidden months.

<p align="center"><img src="docs/figures/study.png" alt="Reported error ratio against real error ratio on 60 made-up series" width="95%"></p>

| Winner's error divided by the error of ETS | Typical ratio | 95% interval |
| :-- | --: | :-: |
| Reported by the tournament | 0.82 | 0.78 to 0.87 |
| Real, on the hidden months | **1.29** | 1.12 to 1.52 |

- **It promised an 18% lower error and delivered a 29% higher one.** It left ETS 46 times: 15 times it was better, 31 times worse.
- **Why so rosy?** It compares 36 strategies on ten overlapping periods. The luckiest one looks best.
- **Luck is not the only reason for the loss.** The adaptive blend, taken every time without looking at its score, also has a 23% higher error than ETS (7% to 42%).
  Most alternatives are simply weaker than ETS on these series.
- **The "80%" ranges held only 52% of the hidden months.** They are much too narrow.
- **Limits.** The made-up series suit ETS well, and this is the small version (100 settings, no trees, no neural networks). On the real data the
  tournament did beat ETS on the public score. The study shows that the *reported* gain can mislead, not that tournaments never work.

Saved numbers and how to rebuild them: [results/](results/README.md).

## See it on one example

**Made-up data, not a real airport.** You see months 1 to 216. What happens in months 217 to 252?

```mermaid
flowchart LR
    A["216 known<br/>months"] --> B["Stand at an<br/>old date"]
    B --> C["Forecast<br/>36 months"]
    C --> D["Compare with<br/>what happened"]
    D --> E["Repeat for<br/>10 dates"]
    E --> F["Choose a winner,<br/>forecast 217-252"]
```

![The forecast, the error at ten past dates, and the hidden months](results/demo/demo.png)

1. **Go back in time.** Stand at month 144 and forget everything after it.
2. **Use only finished tests.** A forecast made at month 108 can be checked: its 36 months end at 144. One made at month 112 cannot, because month 148
   is still unknown. This rule stops leaks.
3. **Search.** 100 settings are tried and the best 20 are kept. They are combined in 36 ways, for example mean, median or learned weights.
4. **Test.** Repeat for ten dates. The winner has an average error of 118.3, ETS 121.1.
5. **Open the hidden months.** Now the winner has 274.6 and ETS 273.2. The small lead is gone, and both errors are more than twice as large.

**What went wrong?** Growth slowed down about ten months before the end of the history. Both models reacted too little.

## Try it in one minute

No download, no GPU, no Kaggle account. About 15 seconds after the install.

```bash
pip install -e ".[demo]"
python scripts/demo.py                # the example above, from data to result
python scripts/demo.py --seed 7       # another made-up airport
python scripts/demo.py --cutoff 150   # the no-leak rule for one month
```

```
You stand at month 150. Everything after it is unknown.
Allowed test dates: 84 to 112 (8 dates).
First blocked date: 116. Its 36 months end at month 152, after 150.
```

The demo uses the functions of the real pipeline with a smaller budget, and then checks its own saved files with `audit.py`.

## Quick start

```bash
pip install -e ".[dev]"
ruff check . && pytest -q                      # 84 tests on the CPU; methods with optional libraries are skipped
python scripts/study.py                        # the study with 60 series, about 5 minutes on 4 cores
python scripts/make_figures.py                 # charts from the saved results
python deploy.py --dry-run demo_output/kernel  # build the Kaggle notebook, upload nothing
```

The full run happens on Kaggle, in a private notebook without internet. It needs a Kaggle account that has joined the competition:

```bash
python deploy.py --slug aviation-overkill-check --smoke   # test all 62 methods first
python deploy.py --slug aviation-overkill                 # full tournament; the last one took about 5 minutes
```

## Layout

```
NOTES.md                 interview notes: ideas, results, limits, questions
src/aviation_overkill/
  features, hierarchy, statistical, learning   the 62 forecast methods
  models                 names, settings, one forecast() for all of them
  search, registry       try settings, keep the good ones, store every fit in SQLite
  ensemble, extensions, uncertainty   combine forecasts, simulate paths
  tournament             nested test over time, winner, reports
  small, synthetic       the small version and made-up series
  audit                  recompute the scores from the saved files
scripts/                 demo, study, charts
results/                 saved numbers behind this page
tests/                   also check that this page matches results/
deploy.py                send the code to a private Kaggle notebook
TODO.md                  the original plan and what is still open
```

## Status and limits

- **The code was repaired after the Kaggle run** (28 December 2026, [list of bugs](NOTES.md#bugs-that-were-fixed)). The scores above come from the older code,
  commit `b6776af`. The repaired code has run on made-up data only, so I do not know if it scores better.
- **Not independent:** the years 2014 to 2016 were already seen during early development, and they are part of the test periods.
- **Never done:** the audit of the real saved output, and automatic deployment from GitHub.
- **No competition data is in this repo.** Results are totals and averages only.

> A learning project. The public score uses only a part of the hidden months. The private score decides, and it is not out yet.

**Data source.** Monthly figures of Dutch airports by CBS StatLine (CC BY 4.0), provided by the
[competition](https://www.kaggle.com/competitions/aviation-forecasting-challenge). The host does not allow using the real later figures.
