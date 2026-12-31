"""Tests of the run summaries, features, labels and time split."""
import numpy as np
import pandas as pd
import pytest

from functions import featurize
from functions.settings import COUNTERS, HOUR, SIGNALS

from .helpers import make_tool, simple_runs


@pytest.mark.filterwarnings("ignore::RuntimeWarning")         # blanks in the first runs are expected
def test_features_do_not_use_the_future():
    """Changing the outcome of run 60 and everything after it must not change the features of runs 0 to 60."""
    w, s, f = make_tool()
    i = 60
    before = featurize.build_features(w, s, f)

    w2, s2, f2 = w.copy(), s.copy(), f.copy()
    now_or_later = w2["w"] >= i
    w2.loc[now_or_later, "readings"] *= 3
    w2.loc[now_or_later, "t1"] += 300
    w2[COUNTERS] = w2[COUNTERS].where(~now_or_later, -5.0)
    sensors = [c for c in s2 if c.split("_")[0] in SIGNALS.values()]
    s2.loc[s2["w"] >= i, sensors] += 100
    f2 = f2[f2["time"] < w["t0"][i]]                          # remove every later fault
    after = featurize.build_features(w2, s2, f2)

    assert before.shape == (len(w), 90)
    pd.testing.assert_frame_equal(before.iloc[:i + 1], after.iloc[:i + 1])
    # The change does reach the next run, so the check above is not passing by accident.
    assert not before.iloc[i + 1].equals(after.iloc[i + 1])


def test_fault_is_assigned_to_the_run_before_it():
    w = simple_runs(range(10))
    # During run 2, in the gap after run 4, and exactly at the start of run 7.
    f = pd.DataFrame({"time": np.array([2.25, 4.75, 7.0]) * HOUR, "fault": ["low", "high", "leak"]})
    y = featurize.make_labels("tool", w, f)["y"]
    assert y.tolist() == [0, 0, 1, 0, 2, 0, 0, 3, 0, 0]


def test_time_split_keeps_the_order_and_drops_runs_that_cross_a_limit():
    w = simple_runs(range(100))
    f = pd.DataFrame({"time": [HOUR], "fault": ["low"]})
    info = featurize.make_labels("tool", w, f)
    train, valid, test = featurize.split(info)
    end = info["t0"].shift(-1)                                # a run's window closes when the next run starts
    record = w["t1"].iloc[-1]
    assert end[train].max() <= 0.60 * record <= info["t0"][valid].min()
    assert end[valid].max() <= 0.75 * record <= info["t0"][test].min()
    assert (info["part"] == "dropped").sum() == 3             # one run at each limit, and the last run


def test_runs_since_counts_from_the_first_run_after_the_fault():
    w = simple_runs(range(6))
    f = pd.DataFrame({"time": [2.75 * HOUR], "fault": ["low"]})
    assert featurize.runs_since(w, f, "low").tolist() == [0, 1, 2, 0, 1, 2]


def test_summarize_finds_runs_and_recovers_a_known_trend(tmp_path, monkeypatch):
    """Two runs of 100 readings. Pressure rises by 6 per hour in the first run and is flat in the second."""
    n = 100
    time = np.arange(2 * n) * 4.0
    d = pd.DataFrame({"time": time, "Lot": np.repeat([1, 2], n), "runnum": 1, "stage": 1, "recipe": 7, "recipe_step": 1})
    for c in [*COUNTERS, *SIGNALS]:
        d[c] = 1.0
    d["FLOWCOOLPRESSURE"] = np.where(time < 4 * n, 10 + 6 * time / HOUR, 10)
    d.loc[[0, 1, n, n + 1], "FLOWCOOLFLOWRATE"] = 0.0         # helium off at the start of each run
    (tmp_path / "train").mkdir()
    d.to_csv(tmp_path / "train" / "T_DC_train.csv", index=False)
    monkeypatch.setattr(featurize, "ROOT", tmp_path)

    wafers, steps = featurize.summarize("T")
    assert wafers["readings"].tolist() == [n, n]
    assert steps["w"].tolist() == [0, 1]
    assert steps["pressure_slope"].tolist() == pytest.approx([6, 0], abs=1e-3)
    assert steps["pressure_scatter"].tolist() == pytest.approx([0, 0], abs=1e-3)
