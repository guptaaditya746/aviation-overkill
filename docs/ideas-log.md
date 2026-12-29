# Ideas log (Aviation Overkill)

## To try

Use [the saved results and failure analysis](../NOTES.md). Treat the public leaderboard as previously seen. Use new series or later observations for confirmation.

### 1. How much search is worth paying for?

Repeat the complete selection process at increasing search budgets on new simulated series and independent monthly traffic series. Include seasonal ETS and a fixed blend. Select inside each training window and score the next 36 months once. Keep related routes together.

**Decision.** Plot inner and outer MAE against compute. Choose the smallest budget that beats ETS and the fixed blend on held-out series with paired intervals below zero for the error difference.

### 2. Can annual growth and monthly seasonality be forecast separately?

Predict annual totals with a damped trend and a recent-growth model. Distribute each total using monthly shares estimated only from past years. Compare with direct monthly forecasts, ETS and the frozen tournament winner. Swap one component at a time.

**Decision.** Require lower 36-month MAE and lower third-year bias on new series. Report annual-level error separately from monthly allocation error and show the worst declines.

### 3. Can forecasts adapt to a break without overreacting?

Build a mixture of short- and long-history forecasts whose weights respond to persistent one-step errors. Simulate sudden drops, gradual recoveries and stable growth. Freeze the trigger before evaluating independent series against fixed weights and a recent-window rule.

**Decision.** Require lower post-break MAE while keeping stable-series error within a proposed 2% of the fixed blend. Report false alarms, recovery time and uncertainty across series.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Tried: worked

| Idea | Result | Note |
| --- | --- | --- |
| Tournament winner | Public MAE 182.71 vs ETS 235.51 | [Real series](../NOTES.md) |

## Tried: did not work (and why)

| Idea | Result | Why |
| --- | --- | --- |
| Trust the selected winner’s own validation score | On 60 simulated series the reported error ratio was 0.82 and the held-out ratio was 1.29 | Reusing selection windows rewards lucky settings. |
