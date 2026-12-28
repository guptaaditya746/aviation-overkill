"""Made-up monthly traffic. No real airport: every number comes from a random generator."""

import numpy as np
import pandas as pd

MONTHS, HORIZON = 216, 36


def make_series(seed):
    """216 months the pipeline may see, and the 36 months after them that it may not see."""
    rng = np.random.default_rng(seed)
    n = MONTHS + HORIZON
    # Growth per year changes a few times, as in a business with good and bad periods.
    cuts = np.sort(rng.choice(np.arange(36, n - 12), 4, replace=False))
    growth = rng.normal(0.05, 0.05, 5)[np.searchsorted(cuts, np.arange(n), side="right")]
    level = 1000 * np.exp(np.cumsum(growth / 12 + rng.normal(0, 0.006, n)))
    # A yearly wave with a summer peak that slowly becomes stronger or weaker.
    month = np.arange(n) % 12
    wave = 0.18 * np.sin(2 * np.pi * (month - 3) / 12) + rng.normal(0, 0.03, 12)[month]
    strength = 1 + rng.normal(0, 0.3) * np.arange(n) / n
    y = level * (1 + wave * strength) * rng.normal(1, 0.02, n)
    y = np.maximum(np.round(y), 1.0)
    return y[:MONTHS], y[MONTHS:]


def sample_file():
    """An empty answer sheet with the same shape as the one on Kaggle."""
    dates = pd.date_range("2017-01-01", periods=HORIZON, freq="MS")
    return pd.DataFrame({"id": dates, "flights": 1000})
