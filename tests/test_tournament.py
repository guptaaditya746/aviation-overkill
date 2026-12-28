"""No look into the future, correct diagnostics, and a full run on made-up data."""
import json

import demo
import deploy
import numpy as np
import pytest

from aviation_overkill.audit import verify
from aviation_overkill.search import rank
from aviation_overkill.small import run_small
from aviation_overkill.synthetic import make_series, sample_file
from aviation_overkill.tournament import audit, mature

TINY = dict(budget=dict(hierarchy=9, growth=10, regression=5), keep=20)


def past_forecasts(y, root):
    summary = run_small(y, sample_file(), root, **TINY)
    with np.load(root / "backtesting/oof.npz") as saved:
        return summary, saved["methods"].tolist(), saved["predictions"]


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    """The same series twice, but the second one has other values after month 180."""
    y, _ = make_series(5)
    changed = y.copy()
    changed[180:] = changed[180:] * 3 + 500
    folder = tmp_path_factory.mktemp("runs")
    return folder, past_forecasts(y, folder / "a" / "run"), past_forecasts(changed, folder / "b" / "run")


def test_forecasts_do_not_see_the_future(two_runs):
    _, (_, names, first), (_, names_changed, second) = two_runs
    assert names == names_changed and first.shape == (10, len(names), 36)
    np.testing.assert_array_equal(first, second)


def test_the_audit_accepts_a_good_run_and_finds_a_wrong_score(two_runs):
    folder, (summary, _, _), _ = two_runs
    sample = folder / "sample.csv"
    sample_file().to_csv(sample, index=False)
    assert verify(folder / "a" / "run", sample, summary["tried"])["origins"] == 10
    report = folder / "b" / "run" / "reports" / "selection.json"
    report.write_text(json.dumps(dict(json.loads(report.read_text()), mae=1.0)))
    with pytest.raises(AssertionError):
        verify(folder / "b" / "run", sample, summary["tried"])


def test_only_finished_test_periods_are_used():
    dates = list(range(84, 181, 4))
    assert mature(dates, 144)[-1] == 108
    assert all(o + 36 <= t for t in (144, 180, 216) for o in mature(dates, t))
    assert "First blocked date: 116" in demo.explain_cutoff(150)


def test_month_errors_have_the_right_calendar_month():
    """A test that starts in May (month 148) reported its January error under another month."""
    y, _ = make_series(1)
    t = 148
    truth = y[t : t + 36]
    wrong_in_january = truth + 100 * ((np.arange(36) + t) % 12 == 0)
    row = audit(y, t, {"x": wrong_in_january}, truth, None)[0]
    assert row["month1"] == 100 and sum(row[f"month{m}"] for m in range(2, 13)) == 0


def test_the_control_has_score_one():
    rng = np.random.default_rng(0)
    truth = rng.normal(100, 10, (4, 36))
    forecasts = truth[:, None] + rng.normal(0, 5, (4, 3, 36))
    assert rank(forecasts, truth, 1)[1] == pytest.approx(1)


def test_the_kaggle_script_can_be_built_without_uploading(tmp_path):
    deploy.build(tmp_path, smoke=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"]
    script = (tmp_path / "run.py").read_text()
    compile(script, "run.py", "exec")
    assert "tournament.py" in script and "synthetic.py" not in script
