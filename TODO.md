# Implementation ledger

Check a box when the code is wired into the Kaggle entry point. Record execution separately in the run log. Each number maps to the research proposal.

- [x] 01 Modular pipeline and reproducible configuration
- [x] 02 Statistical, growth, regression, tree, neural, analog, Bayesian and decomposition models
- [x] 03 Annual allocation, rolling totals, half-year, quarter and monthly reconciliation
- [x] 04 Fold-specific feature engineering and transformations
- [x] 05 Break detection, regime inference and growth scenarios
- [x] 06 Lookbacks, decay, adaptive windows and window blends
- [x] 07 Random, TPE, halving and local search
- [x] 08 Direct, recursive, pooled and multi-output horizon forecasts
- [x] 09 Predictive paths and median comparisons
- [x] 10 Diverse constrained, robust and specialist ensembles
- [x] 11 Historical regime and feature-based gates
- [x] 12 Stress tests, ablations and diagnostics
- [x] 13 Chronological selection with fully observed earlier folds
- [x] 14 ETS-relative ranking and MAE
- [x] 15 Hybrid forecast error corrections
- [x] 16 Staged tournament and recovery
- [x] 17 Adaptive proposals, failures, pruning and provenance
- [x] 18 Kaggle storage, registry and reproducible outputs
- [x] 19 Compute allocation and runtime tracking
- [x] 20 Score targets and benchmark reporting
- [x] 21 Second-tier methods and uncertainty assessment
- [x] 22 End-to-end Kaggle execution and verification

## Handoff

Kaggle completed the full tournament through notebook version 4. All 62 forecast methods passed the three-month-start checks. Version 4 passed the checks for mature training histories, forecasts, paths and sample schema. Per-fit failures and numerical rejections are recorded in the Kaggle registry. See the [private notebook](https://www.kaggle.com/code/adi4r86/aviation-overkill) and its version history for the run reports and submissions. All model inputs and generated outputs live on Kaggle.

The submitted version 3 path median and version 4 change-point blend are available in Kaggle submission history. Version 4 is the preferred candidate. Keep the original ETS control available. Historical windows overlap. The most recent three-year period has already informed earlier development.

### Follow-up work

- [ ] Configure a GitHub Actions dispatch with a scoped Kaggle credential and record the triggering Git SHA. The current launcher can deploy checked-out code with an authenticated CLI.
- [ ] Run the independent saved-output audit in a private Kaggle notebook with the completed run attached. The assertions in the main pipeline ran during the tournament. *28 December 2026: `audit.py` had never run at all. It now runs in the tests and the demo, on made-up data only.*
- [x] Investigate spline configurations with incompatible design dimensions. *Cause: `breaks=0` gives no knots. Fixed and tested on 28 December 2026.*
- [ ] Investigate extreme Gaussian-process outputs (9 rejected fits in version 4). Recheck all issue months on Kaggle after the fixes of 28 December 2026; the fixed code has not run on the real data.
- [ ] Study the remaining underforecast by year and test annual growth sensitivity. Keep the current ranking policy frozen for comparisons.
