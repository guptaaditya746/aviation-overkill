"""The same tournament with a small budget, so that it runs on a laptop in under a minute."""

import json
import time
import warnings
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .master_pipeline import make_folders
from .registry import Registry
from .search import BASE, choose, initial
from .tournament import evaluate, report

# Fast families only: no trees, no neural networks, no Optuna. The Kaggle run tried 2000 settings.
SMALL_BUDGET = dict(
    hierarchy=24, growth=24, regime=12, regression=24, decomposition=6, gaussian=6
)
SCREEN = [84, 96, 108]  # the 36 months after these dates end before the first outer date, 144


def run_small(y, sample, root, budget=SMALL_BUDGET, keep=40, seed=746):
    """Search, nested evaluation and final forecast. Returns the saved summary."""
    root = Path(root)
    make_folders(root)
    started = time.monotonic()
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        db = Registry(root, np.asarray(y, dtype=float))
        initial(db, np.random.default_rng(seed), budget)
        ref = next(k for k, c in db.models.items() if c["method"] == BASE)
        keys = choose(db, list(db.models), SCREEN, keep, ref, 2)
        try:
            evaluate(db, keys, ref, sample)
        finally:
            report(db)
    db.db.close()
    summary = json.loads((root / "reports/selection.json").read_text())
    return dict(summary, tried=len(db.models), seconds=time.monotonic() - started)
