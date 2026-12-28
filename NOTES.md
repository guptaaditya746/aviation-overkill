# Interview notes: Aviation Overkill

Short notes for revision. The [README](README.md) shows the project. This file explains it.
Every result comes from a file in [results/](results/README.md). **Real** results come from Kaggle. **Made-up** results come from series that a
random generator produced, and say nothing about a real airport.

**Contents:** [1 Project](#1-the-project-in-five-sentences) · [2 Pipeline](#2-the-pipeline-in-one-picture) ·
[3 Key ideas](#3-key-ideas) · [4 Results](#4-results-including-the-failures) · [5 Limits](#5-limits) ·
[6 Questions](#6-interview-questions) · [7 Interview kit](#7-interview-kit) · [8 Code to explain](#8-functions-to-explain-line-by-line)

## 1. The project in five sentences

1. The task was to forecast 36 months of flight counts from 216 known months.
2. I built a tournament: 2,000 settings of 62 methods, combined in 37 ways, tested at ten dates in the past.
3. Its winner reported an error 44% below ETS, a simple model; Kaggle's public score showed 22%.
4. On 60 made-up series, a small version of the tournament promised a gain and was typically 29% worse than ETS.
5. The main lesson: with little independent data, more models mean more chances to be fooled by luck.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A["216 months"] --> B["Search<br/>2,000 settings on<br/>early dates"]
    B --> C["Keep 150"]
    C --> D["At each of 10 dates:<br/>keep 20, combine<br/>in 37 ways"]
    D --> E["Compare all<br/>with ETS"]
    E --> F["Winner"]
    F --> G["Forecast<br/>36 months"]
```

- An **origin** is the date at which we make a forecast. A **horizon** of 36 means that we look 36 months ahead.
- The search uses only dates up to month 108. Their results are known at month 144, where the real test starts.
- Everything is stored in a small database (SQLite), so each setting is computed only once per date.

## 3. Key ideas

### 3a. The score: mean absolute error (MAE)

```mermaid
flowchart LR
    A["Forecast 120<br/>truth 100"] --> C["errors<br/>20 and 10"]
    B["Forecast 90<br/>truth 100"] --> C
    C --> D["MAE = 15"]
```

- Take each error without its sign, then the average. The unit is flights per month.
- MAE rewards the **median** of what may happen. That is why one submission is the median of simulated paths.

### 3b. No look into the future

```mermaid
flowchart LR
    A["Stand at<br/>month 144"] --> B{"Test from month 108<br/>ends at 144"}
    A --> C{"Test from month 112<br/>ends at 148"}
    B -->|known| D["may be used"]
    C -->|unknown| E["blocked"]
```

- Rule in code: `origin + 36 <= t` (function `mature`).
- Features, weights and the choice of models follow the same rule.
- **Proof by test:** I change all values after month 180 and run everything again. All forecasts made up to month 180 stay exactly the same.

### 3c. Nested evaluation

```mermaid
flowchart LR
    A["Inner tests<br/>choose models<br/>and weights"] --> B["Outer test<br/>score the choice"]
    B --> C["Compare 37<br/>strategies"]
    C --> D["Choosing here is<br/>not tested again"]
```

- **Inner** level: pick and combine models with past tests. **Outer** level: score the result on months that it has not seen.
- **The weak point:** the winner among 37 strategies is chosen on the outer tests. So its outer score is too good. A third level would need more data than we have.

### 3d. Overlapping tests

![Ten test periods that overlap](docs/figures/overlap.png)

- The dates are 4 months apart, but each test covers 36 months. Neighbours share 32 months.
- So ten tests are not ten independent opinions. It is closer to two.
- This is why "better at ten of ten dates" is weaker than it sounds, and why I give no interval for the real run.

### 3e. The baseline: ETS

```mermaid
flowchart LR
    A["Level<br/>where are we now"] --> D["Forecast"]
    B["Trend<br/>how fast do we grow"] --> D
    C["Season<br/>summer against winter"] --> D
```

- ETS (exponential smoothing) updates level, trend and season each month. Newer months count more.
- My version adds the trend and multiplies the season: if traffic doubles, the summer peak doubles too.
- **A strong baseline is the most useful model in a project.** Without it, 156 would mean nothing.

### 3f. The families of methods

```mermaid
flowchart LR
    A["62 methods"] --> B["Growth × profile<br/>yearly total, then<br/>share per month"]
    A --> C["Statistics<br/>ETS, ARIMA, regression,<br/>state space"]
    A --> D["Change points<br/>use only the time<br/>after a break"]
    A --> E["Machine learning<br/>trees, small<br/>neural networks"]
```

- **Growth × profile** is the most natural idea: how many flights per year, and which share falls in each month?
- **Trees cannot extrapolate.** They never predict a value above what they saw. So they learn the *difference* from the same month last year.

### 3g. Reconciliation

```mermaid
flowchart LR
    A["Monthly<br/>forecast"] --> D["Adjust all<br/>together"]
    B["Quarterly<br/>forecast"] --> D
    C["Yearly<br/>forecast"] --> D
    D --> E["Months add up<br/>to the year"]
```

- Forecasts at different levels disagree. Reconciliation finds monthly values that fit all levels best (MinT method in `hierarchy.py`).

### 3h. Combining forecasts

```mermaid
flowchart LR
    A["10 different<br/>forecasts"] --> B["Simple<br/>mean, median"]
    A --> C["Learned<br/>weights from<br/>past errors"]
    B --> D["Blend"]
    C --> D
```

- Errors partly cancel out, if the models are different. So similar models are skipped (`diverse`).
- Weights are kept near equal (`stack` has a penalty). With few tests, free weights would learn noise.

### 3i. The winner on Kaggle: adaptive blend + recent growth

```mermaid
flowchart LR
    A["Last 12 months"] --> C["Recent-growth forecast<br/>add the same step<br/>each year"]
    B["Median year-on-year change<br/>of the last two years"] --> C
    C --> D["35%"]
    E["Adaptive blend<br/>of models"] --> F["65%"]
    D --> G["Final forecast"]
    F --> G
```

- **The code name `pelt_blend` is misleading.** The code also looks for change points (PELT) and wants to use only the time after the last one. But it always keeps at least 36 months and then uses only the last 24 yearly steps, so the change points never alter this forecast.
- So the winner is a simple idea: a model blend, plus "the last year again, with the recent growth added".

### 3j. Simulated paths and ranges

```mermaid
flowchart LR
    A["Blend"] --> B["Add random growth,<br/>season and past<br/>errors"]
    B --> C["50,000<br/>possible futures"]
    C --> D["Median =<br/>forecast"]
    C --> E["10% to 90%<br/>= range"]
```

- In the real past tests, the 80% range held 86% of the months. On made-up hidden months it held only 52%.
- The sizes of the random shocks were chosen by hand. So the range is not reliable.

### 3k. The winner's curse

![Reported and real error on 60 made-up series](docs/figures/study.png)

- Test many strategies on the same few periods and take the best. Part of its lead is skill, part is luck. The luck does not come back.
- The more strategies and the fewer independent tests, the bigger the problem.
- **What helps:** fewer candidates, a clear rule to stay with the baseline, or one last test period that is used only once.

## 4. Results, including the failures

### Real data

![Past tests and public scores](docs/figures/kaggle_results.png)

| | ETS | Tournament winner | Lower by |
|---|--:|--:|--:|
| Average of ten past tests | 278.79 | 156.36 | 44% |
| Kaggle public score | 235.51 | 182.71 | 22% |

![Where the error comes from](docs/figures/where_error.png)

- **Most of the gain is the yearly level**, not the monthly pattern: 240 falls to 109. For the pattern it is 139 to 112.
- **Year 3 is the hardest:** 205 for the winner, 119 in year 1.
- **Too low on average** by 83 flights per month. The models did not expect such strong growth.
- The first and the last test do not overlap. There the errors were 300.12 against 473.01, and 126.75 against 274.81.
- On 28 December 2026 the submission was on rank 2 of 8 on the public board. The leader had 84.83 two days before, so there is a large gap. This can still change.

### Made-up data

| 60 series, winner against ETS | Ratio of errors | 95% interval |
|---|--:|:-:|
| Reported | 0.82 | 0.78 to 0.87 |
| Real | 1.29 | 1.12 to 1.52 |

### Failures and mistakes

| What went wrong | What I learned |
|---|---|
| Three past periods chose the ridge model (246.92 against 302.46), but its public score was worse (251.19 against 235.51) | Three tests cannot rank similar models |
| The tournament's reported gain was twice the public one | The score of a chosen winner is not a fair estimate |
| On made-up data the small tournament lost to ETS in 31 of 46 cases where it left ETS | Sometimes the honest answer is: keep the baseline |
| Saved ranges were too narrow | Check ranges on data that was not used to build them |
| 19 of 10,698 fits failed on Kaggle (10 spline, 9 Gaussian process) | One failed model must not stop the run; count the failures |
| "Resume" was switched on for the final run, but the code had changed, so everything was computed again | A cache must depend on the code, and then it often does not help |

### Bugs that were fixed

Found on 28 December 2026, after the last submission. Each has a test. **The Kaggle scores come from the code with these bugs.**

| Bug | Effect |
|---|---|
| Season specialist, seasonal correction and path simulation compared different calendar months (tests start in January, May or September) | January errors were used to correct May |
| Error per calendar month was reported under the wrong month | Wrong diagnostic table, no effect on forecasts |
| SSA counted the yearly wave as trend for most settings | The season vanished from these forecasts |
| Tree and ridge learners always kept the column "is it January" instead of the forecast distance | They often did not know how far ahead they were looking |
| Spline without knots crashed | These settings always failed |
| One error correction without a solution stopped the whole tournament | Found by the study on series 1000 to 1059 |
| `audit.py` could only read fixed Kaggle folders and had never run | It now checks each demo run |

The winning blend does not use the season specialist. But its models could include the affected methods, so its score may change a little.

## 5. Limits

- **One real series, about two independent tests.** No honest interval is possible.
- **The public score** covers only a part of the hidden months. The private score is unknown.
- **2014 to 2016 were already seen** during early development.
- **The made-up study depends on my generator.** Its series have a trend that changes at random, which suits ETS. It has 100 settings instead of 2,000.
- **Weak methods remain:** wavelet and EMD forecast a clean series badly, and `markov` finds no solution on some series. They are kept as candidates; the search should drop them.
- **Dead code:** `trend_model` has a "theil" branch that no setting uses. The stress test with a short history gives calendar features the wrong year. Both are only noted, not changed.
- **`confidence()` is a simple version of a model confidence set,** not the full published method. With ten overlapping tests it is only a rough guide.

**Competition rules, in short** (read 28 December 2026): the host says it is a practice environment without extra rules. Kaggle's general rules apply. During the
competition, code may not be shared privately outside the team. Public sharing is allowed, but it must also be on Kaggle's forum or notebooks, under an open-source licence that
allows commercial use. The later real figures are on the internet, and using them is not allowed.

## 6. Interview questions

Answer out loud in under 90 seconds, then open the model answer. Do not learn them by heart: the next question is usually "why?".

**1. What did you want to find out, and what is the answer?**
<details><summary>Model answer</summary>

Does a large search over many models beat one simple model for a 36-month forecast? On Kaggle's public score yes: 183 against 236. But the tournament had promised twice that gain. When I repeated a small version on made-up series, it was typically worse than the simple model. So I trust the public improvement a little, and the tournament's own score not at all.

</details>

**2. How do you validate a time series model?**
<details><summary>Model answer</summary>

I stand at a date in the past, train only on earlier months, forecast 36 months and compare. Then I move the date forward and repeat. A random split would be wrong, because the model would train on months after the ones it predicts.

</details>

**3. How did you prevent leakage?**
<details><summary>Model answer</summary>

One rule: at date t, a past test counts only if all its 36 months are before t. So at month 144 I can use tests up to month 108. The same holds for features, weights and model choice. I also have a test: I change all values after month 180, and every forecast made until then must stay identical.

</details>

**4. What is nested evaluation?**
<details><summary>Model answer</summary>

Two levels. The inner tests choose models and weights. The outer test scores that choice on new months. If I choose and score on the same data, the score is too good. My weak point is that the final winner of 37 strategies was still chosen on the outer tests.

</details>

**5. The winner was better at ten of ten dates. Is that not proof?**
<details><summary>Model answer</summary>

No. The dates are four months apart, and each test covers 36 months, so neighbours share 32 months. Only the first and the last test do not overlap. It is more like two tests than ten. And the winner was picked because it did well on exactly these dates.

</details>

**6. What is the winner's curse?**
<details><summary>Model answer</summary>

If I compare many strategies on little data, the best one is partly just lucky. In my made-up study the winner reported 18 percent less error than ETS, but on hidden months it typically had 29 percent more, with an interval from 12 to 52 percent. Luck explains the rosy report. It does not explain the whole loss: a fixed blend that nobody picked by its score was also 23 percent worse than ETS on these series.

</details>

**7. Then why did it work on Kaggle?**
<details><summary>Model answer</summary>

I see two possible reasons. The blend adds a simple recent-growth forecast, which may suit this series, while my made-up series suit ETS. And it is one series, so luck is possible. One success cannot separate skill from luck.

</details>

**8. Explain ETS.**
<details><summary>Model answer</summary>

It keeps three numbers up to date: the level, the trend and the season. Every month it corrects them a little with the newest value. My version adds the trend and multiplies the season, so the summer peak grows with the traffic.

</details>

**9. Why not just use a big neural network?**
<details><summary>Model answer</summary>

There are only 216 numbers. A network with thousands of weights would learn them by heart. I included small networks as candidates, but they were a small part of the search. For short series, simple models with a clear structure are hard to beat.

</details>

**10. Why can trees not extrapolate, and what did you do?**
<details><summary>Model answer</summary>

A tree predicts an average of training values, so it can never go above the highest one. With growing traffic that fails. So I predict the difference from the same month of last year, divided by the current level. That difference stays in a known range.

</details>

**11. What does combining forecasts do?**
<details><summary>Model answer</summary>

If models make different errors, the errors partly cancel. I first pick models whose errors are not too similar. Then I average them or learn weights. The weights are pulled towards equal, because with few tests free weights learn noise.

</details>

**12. Where does the remaining error come from?**
<details><summary>Model answer</summary>

I split it. If I give the forecast the true yearly totals, only the monthly pattern can be wrong, and the other way round. For ETS the totals cause 240 and the pattern 139. The winner reduced the totals error to 109. So the main problem is growth, not season. The forecasts were still 83 flights too low.

</details>

**13. Can I trust your prediction ranges?**
<details><summary>Model answer</summary>

No. In the past tests the 80 percent range held 86 percent of the months, which looks fine. But on made-up hidden months it held only 52 percent. I chose the size of the shocks by hand. I would now set the width from real past errors and check it on separate series.

</details>

**14. Tell me about a bug you found.**
<details><summary>Model answer</summary>

My past tests started in January, May or September. One part compared the first month of each test, so it compared January with May. The code ran and the numbers looked normal. I found it by asking what each position in the array means. Now one function aligns the calendar months, and a test checks it. My Kaggle scores come from before this fix, and I say so.

</details>

**15. Why does one failed model not stop the run?**
<details><summary>Model answer</summary>

With ten thousand fits, some always fail. Each fit runs inside a guard. A failure is written to the database with its message, and the model is dropped. In the final run 19 of 10,698 failed. But one place had no guard, and my study found it: a correction without a solution stopped everything.

</details>

**16. How is the project tested without the competition data?**
<details><summary>Model answer</summary>

A generator makes series with trend, breaks and season. Each method must return 36 finite numbers. In CI that covers 56 of 62 methods; six need optional libraries. A small tournament runs from start to end, and a separate script recomputes the scores from the saved files. Another test compares the README with the saved results. CI runs this on two Python versions.

</details>

**17. What would you do differently?**
<details><summary>Model answer</summary>

Start small: ETS, a yearly growth model and a recent-growth model, and their average. Keep the last three years closed until the end. Leave ETS only if the gain is large and has a reason. And test the whole selection method on made-up or other public series first, because there I can see if it works.

</details>

**18. Would a fixed, simple blend have done as well as the tournament?**
<details><summary>Model answer</summary>

On my made-up series, neither was good: the tournament's winner had 29 percent more error than ETS, the fixed adaptive blend 23 percent more. The intervals overlap, so I cannot rank the two. The fixed blend has one advantage: its past score was honest, because nobody picked it for that score. On the real series I have no answer, because I did not submit a fixed blend.

</details>

## 7. Interview kit

```mermaid
flowchart LR
    A["Question<br/>do more models<br/>help?"] --> B["Test<br/>10 past dates,<br/>no leaks"]
    B --> C["Kaggle<br/>22% better, not<br/>the promised 44%"]
    C --> D["Check<br/>60 made-up series"]
    D --> E["Lesson<br/>winners are<br/>too optimistic"]
```

**60-second pitch** (practise it, then use your own words)

> For a small Kaggle competition I had to forecast three years of monthly flights from eighteen years of history. I built a tournament. It tries two thousand settings of
> sixty-two methods, combines the best ones, and tests them at ten dates in the past without looking into the future. The winner reported an error 44 percent below a standard
> model called ETS. On the public leaderboard it was 22 percent. That difference interested me more than the score. So I made sixty artificial series where I know
> the future, and ran a small version of the same tournament. It promised a gain every time it left the simple model, but in two of three of these cases the simple model was better. One reason is that the ten tests
> overlap, so there is little independent evidence, and the luckiest strategy wins. My lesson: first check the selection method, then trust its score.

**CV bullet points** (use only what you can explain)

- Built a forecasting tournament for a 36-month horizon (62 methods, 2,000 settings) with leak-free nested backtesting; public Kaggle MAE 182.7 against 235.5 for the ETS baseline (competition still open).
- Measured the optimism of model selection on 60 simulated series: the reported error ratio of 0.82 against the baseline became 1.29 on hidden data.
- Found and fixed bugs in calendar alignment and feature selection that raised no error; added 84 tests, an independent result audit and CI on two Python versions.

**Be ready for these follow-ups**
- *"So your tournament is bad?"* It helped on the public score of one real series. On simulated series its choice was not reliable. I say both.
- *"What was your part?"* Say openly that you worked with an AI assistant. Then explain one decision and its reason, for example the rule for allowed test dates.
- *"What is your final rank?"* Until the competition ends, only the public score is known. Update this answer after 30 December 2026.

## 8. Functions to explain line by line

| Function | File | Say this |
|---|---|---|
| `mature` | `src/aviation_overkill/tournament.py` | A past test may be used only when its 36 months are over |
| `rank` | `src/aviation_overkill/search.py` | Mean, worst, median and spread of the error, each divided by ETS, with weights 65, 20, 10 and 5% |
| `align_months` | `src/aviation_overkill/features.py` | Shift each block so that January is compared with January |
| `extrapolate` | `src/aviation_overkill/hierarchy.py` | Ten ways to continue a trend; damping makes the growth slow down |
| `allocate`, `profile` | `src/aviation_overkill/hierarchy.py` | Forecast the yearly total, then split it into months |
| `stack` | `src/aviation_overkill/ensemble.py` | Weights that sum to one, at most 40% each, pulled towards equal |
| `pelt` | `src/aviation_overkill/extensions.py` | Best cuts of the growth series, with a penalty for each cut |
| `Registry.fit` | `src/aviation_overkill/registry.py` | Look it up, or compute it, check it, and store result or error |
| `one_series`, `typical` | `scripts/study.py` | Run, open the hidden months, average the error ratios |
