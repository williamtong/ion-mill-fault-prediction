"""Explain the GBMs: importance, Shapley values and single runs."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from IPython.display import display

from .settings import COLOR, FAULTS

# Words for the label of a run, used in the figure titles.
KIND = {0: "faultless", **{k: f"{f} fault" for k, f in enumerate(FAULTS, 1)}}


def gain_share(model, n_features):
    """Importance: each feature's share (%) of the total gain over all splits in all trees."""
    g = np.zeros(n_features)
    # scikit-learn has no public function for the gain, so it is read from the model's internal trees.
    # A split is a node that is not a leaf. Its gain is how much it reduced the training error.
    for trees in model._predictors:
        for tree in trees:
            split = tree.nodes[tree.nodes["is_leaf"] == 0]
            np.add.at(g, split["feature_idx"].astype(int), split["gain"])
    return 100 * g / g.sum()


def ranked(f, importance, loss):
    """Every feature the model used, most important first."""
    # loss: loss in test AUC when the feature is shuffled, only known for the top features. The others are left blank.
    s = importance[importance > 0].sort_values(ascending=False)
    t = pd.DataFrame({"rank": range(1, len(s) + 1), "feature": s.index, "importance (%)": s.map("{:.2f}".format).to_numpy(),
                      "loss in test AUC when shuffled": [f"{loss[n]:+.3f}" if n in loss else "" for n in s.index]})
    print(f"{f.capitalize()} model: {len(s)} of {len(importance)} features used")
    with pd.option_context("display.max_rows", None):
        display(t.set_index("rank"))


def shapley_figure(f, shapley, share, y, show=15):
    """Left: average size of each feature's Shapley value. Right: one dot per run, for a sample of the runs."""
    # share: each feature's share of the total Shapley size (%). y: actual results of the runs.
    k, rng = FAULTS.index(f) + 1, np.random.default_rng(0)
    names, size = share.index, share.to_numpy()
    order = np.argsort(-size)
    # Draw all the fault runs and 5,000 random faultless runs, because one dot per run for all runs would be too many.
    some = np.r_[rng.choice(np.flatnonzero(y == 0), 5000, replace=False), np.flatnonzero(y == k)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 0.36 * show + 1.4), width_ratios=[1, 2])
    a.bar_label(a.barh(range(show), size[order[:show]], color=COLOR[f], height=0.7), fmt="%.1f", padding=3, fontsize=8)
    a.set_yticks(range(show), [names[j].replace("_", " ") for j in order[:show]], fontsize=9)
    a.set_ylim(show - 0.4, -0.6)
    a.margins(x=0.15)
    a.set(xlabel="Share of total Shapley size (%)", title=f"{f.capitalize()} model: top {show} features")
    top = order[:show]
    shap.plots.beeswarm(shapley[some][:, top], max_display=show, order=np.arange(show), ax=b, plot_size=None, show=False, s=9)
    b.set_ylim(-0.4, show - 0.4)
    b.set_yticks([])
    b.set_xlabel("Shapley value (log odds): left lowers the risk, right raises it", fontsize=10)
    b.set_title("Each dot is one test run")
    b.tick_params(labelsize=9)
    fig.tight_layout()
    plt.show()


def compare(shapley, share, importance, loss):
    """Shapley and importance rankings side by side."""
    # size: one row per run, one column per feature.
    size = np.abs(shapley.values)
    t = pd.DataFrame({"Shapley share (%)": share, "importance (%)": importance})
    t["Shapley rank"] = t["Shapley share (%)"].rank(ascending=False, method="first").astype(int)
    t["importance rank"] = t["importance (%)"].rank(ascending=False, method="first").astype(int)
    biggest = -np.sort(-size, axis=0)[: len(size) // 100]                 # each feature's 1% most affected runs
    t["from its top 1% of runs (%)"] = 100 * biggest.sum(axis=0) / np.maximum(size.sum(axis=0), 1e-12)
    t["loss in test AUC when shuffled"] = pd.Series(loss)
    return t


def readable(name, v):
    """Feature name and value in everyday units."""
    # Drop the feature group (the first word) and "log" from the name.
    text = name.split("_", 1)[1].replace("_", " ").replace("log ", "")
    if np.isnan(v):
        return f"{text}: no value"
    if "_log_rate_" in name:
        return f"past rate of {name.split('_')[-1]} = {1000 * np.exp(v):.2g} per 1,000 h"
    if "_log_" in name or "_past_" in name:                       # stored as log(1 + value)
        v = np.expm1(v)
    return f"{text} = {v:,.0f}" if abs(v) >= 100 or abs(v - round(v)) < 1e-3 else f"{text} = {v:.2g}"


def find_runs(fault, p, y, runs, kind="caught", most=None, flag=0.05):
    """Runs that were caught, missed or false alarms, riskiest first. p = predictions, y = actual results, runs = tool and day."""
    # risky = True for the 5% of runs with the highest predicted risk (or the share given by flag).
    hit, risky = y == FAULTS.index(fault) + 1, p >= np.quantile(p, 1 - flag)
    keep = {"caught": hit & risky, "missed": hit & ~risky, "false alarm": (y == 0) & risky}[kind]
    t = runs[["tool", "day"]].round(1).assign(p=p)[keep].sort_values("p", ascending=False).head(most or len(p))
    t["runs rated riskier"] = [f"{100 * (p > v).mean():.1f}%" for v in t["p"]]
    t["p"] = [f"{100 * v:.2g}%" for v in t["p"]]
    return t.rename(columns={"p": "probability"}).rename_axis("run")


def explain(fault, run, shapley, p, data, y, runs, features=12):
    """Show how the features moved one run's prediction. p, data, y and runs cover the same runs as shapley."""
    # Same Shapley values, but with feature names and values that are easier to read.
    e = shapley[run]
    named = shap.Explanation(e.values, float(np.ravel(e.base_values)[0]), feature_names=[readable(n, v) for n, v in data.loc[run].items()])
    shap.plots.waterfall(named, max_display=features, show=False)
    # Turn the starting point from log odds into a probability.
    start, r = 1 / (1 + np.exp(-named.base_values)), runs.loc[run]
    fig = plt.gcf()
    fig.set_size_inches(9, 0.42 * features + 1.6)
    fig.suptitle(f"{fault.capitalize()} model, run {run}: {r['tool']}, day {r['day']:.0f}. Actual result: {KIND[y[run]]}\n"
                 f"Starts at {100 * start:.2g}%, predicts {100 * p[run]:.2g}%. {100 * (p > p[run]).mean():.1f}% of test runs were rated riskier",
                 fontsize=10, y=1.03)
    plt.show()
