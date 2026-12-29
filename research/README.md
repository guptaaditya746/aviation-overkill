# Selection bias in forecasting

**How much search improves future flight forecasts?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Searching many forecasts on a short series can produce optimistic validation scores. The earlier tournament gained less on the public data than in backtests. [Read the reference](https://arxiv.org/abs/2605.01608)

Start with [the existing project entry point](../scripts/study.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | fixed ETS forecast |
| Candidate | nested model tournament |
| Outcome | 36-month MAE (lower is better) |
| Independent unit | independent traffic series |
| Development grid | number of configurations · 10, 50, 200 |

Tune only on earlier cutoffs. Reserve the next 36 months and use independent series for outer evaluation.

**Source fields.** series family, cutoff, horizon, forecast, actual count and search budget. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Average absolute monthly forecast errors over 36 months. Aggregate related routes together before resampling.

**What could produce a misleading win?** Reusing the winning validation window measures selection luck. Plot inner versus outer errors across budgets.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
