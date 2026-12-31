"""Tests of the models and scores."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from functions import models
from functions.feature_select import tool_groups


def test_true_scale_undoes_the_fault_weight():
    p = np.array([0.001, 0.02, 0.5])
    w = 300
    weighted = w * p / (w * p + 1 - p)                        # odds multiplied by w
    assert models.true_scale(weighted, w) == pytest.approx(p)


def test_same_tool_auc_ignores_differences_between_tools():
    """Tool B has higher risks overall. That raises the ROC-AUC of all tools, but not the same-tool AUC."""
    rng = np.random.default_rng(0)
    tools = np.repeat(["A", "B"], 1000)
    hit = rng.random(2000) < np.where(tools == "A", 0.01, 0.20)
    p = rng.random(2000) + 10 * (tools == "B")
    assert roc_auc_score(hit, p) > 0.65
    by_hand = sum(hit[tools == t].sum() * roc_auc_score(hit[tools == t], p[tools == t]) for t in "AB") / hit.sum()
    assert models.same_tool_auc(p, hit, tools) == pytest.approx(by_hand)
    assert models.same_tool_auc(p, hit, tools) == pytest.approx(0.5, abs=0.06)


def test_false_alarm_share_matches_same_tool_auc():
    """The two are calculated in different ways, and 1 minus the average share must equal the AUC, also with ties."""
    rng = np.random.default_rng(1)
    tools, hit = rng.choice(["A", "B", "C"], 600), rng.random(600) < 0.1
    p = rng.random(600).round(1)
    share = models.false_alarm_at(p, hit, ~hit, tools)
    assert 1 - share.mean() == pytest.approx(models.same_tool_auc(p, hit, tools))


def test_baseline_pulls_short_records_toward_the_average():
    info = pd.DataFrame({"tool": ["A"] * 8000 + ["B"] * 10, "y": [1] * 80 + [0] * 7920 + [1] * 5 + [0] * 5})
    rows = np.ones(len(info), bool)
    p = models.baseline(info, rows, rows)
    assert p.sum(axis=1) == pytest.approx(1)
    assert p[0, 1] == pytest.approx(0.01, rel=0.05)           # long record: close to its own rate of 1%
    assert p[-1, 1] < 0.02                                    # 5 faults in 10 runs, but far below 50%


@pytest.mark.parametrize("model", [models.make_logistic(10), models.make_trees(30)], ids=["logistic", "GBM"])
def test_models_learn_a_clear_pattern_and_accept_blanks(model):
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(3000, 3)), columns=["a", "b", "c"])
    y = np.where(X["a"] > 1, 2, 0)                            # only "none" and "high" occur
    X.loc[::10, "b"] = np.nan
    p = models.four_columns(model.fit(X, y), X)
    assert p.shape == (3000, 4)
    assert p.sum(axis=1) == pytest.approx(1)
    assert p[:, [1, 3]].max() < 1e-6                          # low and leak were never seen
    assert roc_auc_score(y == 2, p[:, 2]) > 0.95


def test_tool_groups_never_split_a_tool():
    """L1 is scored on tools it has not seen, so all runs of a tool must be in one group."""
    tools = np.repeat([f"T{i}" for i in range(20)], 50)
    group = tool_groups(np.random.default_rng(3).random(1000) < 0.05, tools)
    assert pd.Series(group).groupby(tools).nunique().eq(1).all()
    assert set(group) == {0, 1, 2, 3, 4}
