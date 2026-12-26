# Aviation Overkill

A private experiment runner for the [Aviation Forecasting Challenge](https://www.kaggle.com/competitions/aviation-forecasting-challenge). Forecast 36 monthly commercial traffic counts from the supplied monthly history. Kaggle evaluates mean absolute error.

[Implementation ledger](TODO.md) · [Kaggle research notebook](https://www.kaggle.com/code/adi4r86/aviation-overkill) · [Model checks](https://www.kaggle.com/code/adi4r86/aviation-overkill-check)

## Reproduce a run

Use an authenticated Kaggle CLI with competition access. The launcher checks Python syntax, packages source in a temporary directory, and starts a private CPU notebook. Competition files, fitted models, prediction paths, backtests, and submission files stay on Kaggle. The notebook runs with internet disabled.

```sh
python deploy.py --slug aviation-overkill-check --smoke
python deploy.py --slug aviation-overkill
kaggle kernels status adi4r86/aviation-overkill
kaggle kernels logs adi4r86/aviation-overkill -f
```

For recovery, attach a completed private notebook output with `--resume adi4r86/aviation-overkill-screen`. The loader accepts a SQLite cache only when its key matches the training series and forecast source files. A changed model implementation forces recomputation. Resume depends on Kaggle publishing an output snapshot. SQLite commits during a session alone cannot recover a terminated worker. The package versions and hashes are captured in each run. Kaggle image changes can affect numerical results.

## How forecasts are selected

1. Use 25 origins four months apart with a 36-month horizon. Screen at observations 84, 96 and 108. These outcomes mature by observation 144. Random configurations, Optuna TPE trials, parent crossover and local mutations share the same screen.
2. Keep controls and a family quota while reducing the field to 500 and then 150 configurations. At each of ten outer origins from 144 to 180, use only earlier origins whose 36 outcomes have matured. Refit and reduce to 50 and then 20. Feature selection, transforms, regimes, profiles, and training labels use the available prefix. Use a diverse subset of up to ten forecasts to train blends and simulate paths.
3. For each strategy calculate average, maximum, median and standard deviation of origin MAE relative to ETS. The composite weights are 65%, 20%, 10% and 5%. A challenger must lower both mean MAE and composite score, win at least six dates and keep its worst MAE within 110% of the ETS worst. The final choice uses all ten outer dates, which makes the reported winner's error optimistic. Only the two endpoints have disjoint outcomes. The last three historical years were studied earlier.
4. Save the selected 36 values in the competition sample order, plus alternative files in the Kaggle output. Review the saved policy, errors, sensitivity and daily allowance before sending a frozen candidate. No public scores enter the ranking code.

## Code map

| Source | Responsibility |
| --- | --- |
| [master_pipeline.py](src/master_pipeline.py) | Input validation, thread limits, smoke checks, execution |
| [registry.py](src/registry.py) | SQLite fit cache, forecast buffers, settings, warnings, failures and decisions |
| [features.py](src/features.py) | Calendar, historical states, segmentation, transformations of lag histories |
| [hierarchy.py](src/hierarchy.py) | Growth curves, annual profiles, temporal aggregation and reconciliation |
| [statistical.py](src/statistical.py) | Dynamic linear models, seasonal regression, ARIMA, smoothing, regimes, decompositions and Gaussian processes |
| [learning.py](src/learning.py) | Direct anchors with interpolation, recursive, hybrid, pooled and multi-output learning |
| [models.py](src/models.py) | Forecast dispatch, controls, configuration domains and history alignment |
| [search.py](src/search.py) | Proposal budgets, ranking, pruning, local and genetic search |
| [ensemble.py](src/ensemble.py) | Error correlation, stacking, historical gates, specialist weights and residual correction |
| [extensions.py](src/extensions.py) | Seasonal partial pooling, GP mixtures, change points, ablation and cost reporting |
| [uncertainty.py](src/uncertainty.py) | Growth scenarios, block resampling, path draws and exploratory uncertainty |
| [tournament.py](src/tournament.py) | Nested evaluation, error attribution, robustness, final selection, candidate creation and reports |

## Reading the Kaggle output

The output root is `/kaggle/working/aviation_overkill`. Start with `reports/selection.json`, `reports/ranking.csv`, and `backtesting/by_origin.csv`. The total-only diagnostic holds the observed monthly shares fixed and tests forecast totals. The share-only diagnostic supplies observed totals to predicted profiles. Each is a counterfactual diagnostic after forecasting. Their absolute errors can offset each other and should be interpreted separately.

Use `ensembles/origin_*.json` to trace member IDs and weights, `configs/registry.json` for parameters and `checkpoints/*.sqlite` for model forecasts. The SQLite schema stores one native float64 vector of length 36 per successful model and date. The experiment table lists warning and error details. All final forecasts and the complete source are saved by the private Kaggle notebook.

The simulation uses explicitly chosen shock scaling. Check path coverage against the saved historical outcomes. Dependence among overlapping origins limits the bootstrap, model confidence set and empirical interval estimates. Compute percentages in the proposal are planning targets. The scheduler uses per-family configuration budgets and measured fit times with successive halving.
