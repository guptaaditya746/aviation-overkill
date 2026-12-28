"""Every forecast method and every bug that was fixed."""
import numpy as np
import pytest

from aviation_overkill import ensemble
from aviation_overkill.features import align_months, feature_row
from aviation_overkill.hierarchy import aggregate, hierarchy
from aviation_overkill.learning import HORIZON_COLUMN
from aviation_overkill.models import GROUPS, SPACE, config, forecast
from aviation_overkill.synthetic import make_series

NEEDS_EXTRA = {"cat": "catboost", "lgb": "lightgbm", "xgb": "xgboost", "mlp": "torch", "gru": "torch", "nbeats": "torch"}
METHODS = [(g, m) for g, names in GROUPS.items() for m in names]
FIRST = {k: v[0] for k, v in SPACE.items()}


def clean_series(n):
    t = np.arange(n)
    return (300 + 3 * t) * (1 + 0.2 * np.sin(2 * np.pi * t / 12))


def test_there_are_62_methods():
    assert len(METHODS) == 62


@pytest.mark.parametrize("group,method", METHODS)
def test_every_method_gives_36_numbers(group, method):
    if method in NEEDS_EXTRA:
        pytest.importorskip(NEEDS_EXTRA[method])
    y, _ = make_series(3)
    c = config(group, method, {k: v[-1] for k, v in SPACE.items()})
    try:
        p = forecast(y[:108], c)
    except RuntimeError as error:  # known: this model has no solution on some series; the registry records it
        assert method == "markov" and "Steady-state" in str(error)
        return
    assert p.shape == (36,) and np.isfinite(p).all()


def test_spline_works_without_knots():
    """breaks=0 crashed: patsy cannot build a spline from an empty knot list."""
    c = config("regression", "spline", dict(FIRST, breaks=0, window=84, k=2))
    assert np.isfinite(forecast(clean_series(84), c)).all()


@pytest.mark.parametrize("k", [1, 3, 6])
def test_ssa_keeps_the_yearly_wave(k):
    """For k > 1 the yearly wave was counted as trend and disappeared from the forecast."""
    c = config("decomposition", "ssa", dict(FIRST, window=144, growth="linear", damp=1.0, k=k))
    y = clean_series(180)
    p = forecast(y[:144], c)
    assert np.abs(p - y[144:]).mean() < 0.05 * y[144:].mean()


def test_pooled_learners_get_the_forecast_distance():
    """The column that was always kept was "is it January", not the distance h."""
    history = tuple(clean_series(60))
    assert [feature_row(history, h, 0)[HORIZON_COLUMN] for h in (1, 7, 36)] == [1, 7, 36]


def test_align_months_compares_the_same_calendar_month():
    origins, t = [84, 88, 92], 144
    month = np.array([(o + np.arange(36)) % 12 for o in origins])
    assert (align_months(month, origins, t) == (t + np.arange(36)) % 12).all()


def test_reconciled_months_add_up():
    y = clean_series(96)
    p = hierarchy(y, dict(method="mint", growth="linear", profile="median", damp=1.0, alpha=0.1))
    assert p.shape == (36,)
    assert np.allclose(aggregate(12) @ p, [p[:12].sum(), p[12:24].sum(), p[24:].sum()])


def test_one_failed_correction_does_not_stop_the_tournament(monkeypatch):
    """A SARIMA fit without a solution ended the whole run."""
    import statsmodels.tsa.statespace.sarimax as sarimax

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("no solution")

    monkeypatch.setattr(sarimax, "SARIMAX", broken)
    rng = np.random.default_rng(0)
    truth, forecast_36 = rng.normal(100, 5, (4, 36)), np.full(36, 100.0)
    out = ensemble.correction(rng.normal(100, 5, (4, 36)), truth, forecast_36)
    np.testing.assert_array_equal(out["sarima_error"], forecast_36)
