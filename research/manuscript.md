# Selection bias in forecasting — working manuscript

## Abstract

Searching many forecasts on a short series can produce optimistic validation scores. The earlier tournament gained less on the public data than in backtests. We propose a paired study of nested model tournament against fixed ETS forecast. The primary question is whether the change improves 36-month MAE on unseen groups.

## Methods

Tune only on earlier cutoffs. Reserve the next 36 months and use independent series for outer evaluation. The proposed search varies number of configurations over 10, 50, 200. We select the best mean development gain, resolving ties by the listed order. Each independent traffic series contributes equally to the exploratory estimate.

Average absolute monthly forecast errors over 36 months. Aggregate related routes together before resampling.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| 36-month MAE | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Reusing the winning validation window measures selection luck. Plot inner versus outer errors across budgets. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[Forecast selection instability](https://arxiv.org/abs/2605.01608)
