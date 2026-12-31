"""Train the models and score them.

Names used throughout this file:
- hit, clean: True for runs with the fault being predicted, True for faultless runs.
- p: predicted probabilities. info: one row per run, from make_labels() in featurize.py.
- k: number of a fault (1 low, 2 high, 3 leak).
- fit, train, valid, score: True and False for every run: which runs to learn from, and which to predict.
"""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .settings import FAULTS

# ===== Models =====


def make_logistic(penalty):
    """Logistic regression with an L2 penalty, in three steps: fill blanks with the median, standardize, fit.

    The steps form one pipeline, so the medians, means and standard deviations always come from the runs it is trained on.
    A larger penalty gives smaller weights and a simpler model.
    """
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(alpha=penalty, max_iter=1000))


def make_trees(rounds):
    """GBM (gradient boosted trees): many small decision trees, each correcting the errors of the ones before it.

    rounds is the number of trees. Small steps (learning_rate), few leaves per tree and at least 200 runs per leaf
    limit how closely the model can follow noise. Blank features need no filling: the trees handle them.
    """
    return HistGradientBoostingClassifier(max_iter=rounds, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=200,
                                          l2_regularization=10, early_stopping=False, random_state=0)


def four_columns(model, data):
    """Predicted probability of none, low, high and leak, also when the training data had no fault of some type."""
    # Start every outcome at a tiny probability, fill in the ones the model knows, then make each row add up to 1.
    p = np.full((len(data), 4), 1e-7)
    p[:, model.classes_] = model.predict_proba(data)
    return p / p.sum(axis=1, keepdims=True)


def baseline(info, fit, score):
    """Predict each tool's own past fault rate, pulled toward the average of all tools."""
    overall = np.bincount(info.loc[fit, "y"], minlength=4) / fit.sum()
    p = np.zeros((score.sum(), 4))
    tools_scored = info.loc[score, "tool"].to_numpy()
    for t in np.unique(tools_scored):
        y = info.loc[fit & (info["tool"] == t).to_numpy(), "y"]
        # Works as if every tool had 2,000 extra runs at the average rate, so a tool with a short record stays close to the average.
        rate = (np.bincount(y, minlength=4) + 2000 * overall) / (len(y) + 2000)
        p[tools_scored == t] = rate
    p = np.maximum(p, 1e-7)
    return p / p.sum(axis=1, keepdims=True)


def fault_weight(hit, weighting):
    """How many other runs one fault run counts as."""
    # Balanced: other runs per fault run, so that both groups have the same total weight.
    balanced = (~hit).sum() / hit.sum()
    return {"no weighting": 1.0, "square root": np.sqrt(balanced), "balanced": balanced}[weighting]


def train_gbm(data, hit, rounds, weighting, settings):
    """Train one GBM. The settings are listed in the notebook."""
    w = fault_weight(hit, weighting)
    scale = len(hit) / ((~hit).sum() + w * hit.sum())       # keeps the average weight at 1, like scikit-learn's "balanced"
    model = HistGradientBoostingClassifier(max_iter=rounds, class_weight={False: scale, True: scale * w}, **settings)
    start = perf_counter()
    model.fit(data, hit)
    print(f"  {weighting:<13} {hit.sum():>4} faults in {len(hit):,} runs, weight {w:>7,.1f}, {model.n_iter_} trees, {perf_counter() - start:.1f} s")
    return model


def true_scale(p, w):
    """Take the weight back out, so p is back on the scale of real fault rates."""
    # Training with weight w multiplies the odds p / (1 - p) by about w. This divides the odds by w again.
    return p / (p + w * (1 - p))


def one_fault_gbm(X, y, train, valid, cols, k):
    """GBM for fault k. Returns its validation predictions and the number of rounds, chosen on validation."""
    yt, yv = y[train], y[valid]
    # Train once with 300 trees. staged_predict_proba gives the predictions after each tree, so every 10th number of trees
    # can be scored without training again. The number with the lowest log loss is returned.
    m = make_trees(300).fit(X.loc[train, cols], yt == k)
    tries = [(cost(yv == k, q[:, 1]).mean(), i, q[:, 1]) for i, q in enumerate(m.staged_predict_proba(X.loc[valid, cols]), 1) if i % 10 == 0]
    _, rounds, p = min(tries, key=lambda r: r[0])
    return p, rounds


def one_fault_logistic(X, y, train, valid, cols, k):
    """Logistic regression for fault k. Returns its validation predictions, with the penalty chosen on validation."""
    yt, yv = y[train], y[valid]
    tries = [make_logistic(a).fit(X.loc[train, cols], yt == k).predict_proba(X.loc[valid, cols])[:, 1] for a in (1000, 100, 10)]
    return min(tries, key=lambda p: cost(yv == k, p).mean())


def train_both(X, y, train, valid, cols):
    """Logistic regression and GBM for all faults at once. Returns their validation predictions."""
    yt, yv = y[train], y[valid]
    # Try three penalties and every 20th number of trees, and keep the predictions with the lowest log loss.
    tries = [four_columns(make_logistic(a).fit(X.loc[train, cols], yt), X.loc[valid, cols]) for a in (1000, 100, 10)]
    trees = make_trees(300).fit(X.loc[train, cols], yt)
    staged = [q for i, q in enumerate(trees.staged_predict_proba(X.loc[valid, cols]), 1) if i % 20 == 0]
    return {"logistic": min(tries, key=lambda p: loss(yv, p)), "GBM": min(staged, key=lambda p: loss(yv, p))}


def settings_for(X, y, train, valid, cols, k, penalties, rounds):
    """Logistic penalty and GBM rounds for fault k, chosen on validation."""
    fit_y, hit = y[train] == k, y[valid] == k
    # Log loss of every penalty and every number of rounds. The lowest one of each is returned.
    logit = {a: cost(hit, make_logistic(a).fit(X.loc[train, cols], fit_y).predict_proba(X.loc[valid, cols])[:, 1]).mean() for a in penalties}
    trees = make_trees(max(rounds)).fit(X.loc[train, cols], fit_y)
    gbm = {i: cost(hit, p[:, 1]).mean() for i, p in enumerate(trees.staged_predict_proba(X.loc[valid, cols]), 1) if i in rounds}
    return min(logit, key=logit.get), min(gbm, key=gbm.get)


def predict(X, y, fit, score, kept, settings):
    """Train both models for each fault on the `fit` runs and predict the `score` runs."""
    p = {}
    for k, f in enumerate(FAULTS, 1):
        cols, (penalty, rounds) = kept[f], settings[f]
        # Every fault gets its own two models, with its own features and settings.
        for name, model in zip(("logistic", "GBM"), (make_logistic(penalty), make_trees(rounds))):
            p[f, name] = model.fit(X.loc[fit, cols], y[fit] == k).predict_proba(X.loc[score, cols])[:, 1]
    return p


# ===== Scores =====


def loss(y, p):
    """Log loss over the four outcomes."""
    return log_loss(y, p, labels=[0, 1, 2, 3])


def cost(hit, p):
    """Penalty of each run: large when the model is confidently wrong."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.where(hit, np.log(p), np.log(1 - p))


def four_way_cost(y, p):
    """Penalty of each run for a model that predicts all four outcomes at once."""
    # p[run number, actual outcome]: the probability the model gave to what really happened.
    return -np.log(p[np.arange(len(y)), y])


def scores(info, rows, p, p_base):
    """Scores of a model that predicts all four outcomes: improvement in log loss over the baseline, and test AUC of each fault."""
    y = info.loc[rows, "y"].to_numpy()
    out = {"improvement over baseline (%)": 100 * (1 - loss(y, p) / loss(y, p_base))}
    for k, name in enumerate(FAULTS, 1):
        # Compare runs with this fault with faultless runs. Runs with another fault are left out.
        keep = (y == 0) | (y == k)
        out[f"AUC {name}"] = roc_auc_score(y[keep] == k, p[keep, k]) if (y == k).any() else np.nan
    return out


def same_tool_auc(p, hit, tools, clean=None, among=None):
    """AUC inside each tool, averaged with the number of faults as weight.

    clean: runs to compare the faults with (default: every other run). among: score only the faults in this group.
    """
    hit = hit if among is None else hit & among
    total = 0
    # Only tools that have this fault can be scored. Each tool's AUC counts once per fault run.
    for t in np.unique(tools[hit]):
        rows = tools == t
        if clean is not None:
            rows = rows & (hit | clean)
        total += hit[rows].sum() * roc_auc_score(hit[rows], p[rows])
    return total / hit.sum() if hit.any() else np.nan


def all_scores(p, y, tools, base):
    """Improvement over the baseline, average precision and same-tool AUC of each fault, for a model that predicts all four outcomes."""
    out = {"improvement (%)": 100 * (1 - loss(y, p) / loss(y, base))}
    for k, fault in enumerate(FAULTS, 1):
        out[f"avg precision {fault} (%)"] = 100 * average_precision_score(y == k, p[:, k])
    for k, fault in enumerate(FAULTS, 1):
        out[f"same-tool AUC {fault}"] = same_tool_auc(p[:, k], y == k, tools)
    return out


def difference(cost_a, cost_b, cost_base, tools, draws=4000):
    """Gain of model a over model b in points of improvement, with a 95% range from resampling whole tools. Takes the cost of each run."""
    # Total cost of each tool, for model a, model b and the baseline.
    names = np.unique(tools)
    la, lb, l0 = (np.array([c[tools == t].sum() for t in names]) for c in (cost_a, cost_b, cost_base))
    # Each draw picks as many tools as there are, with repeats. Whole tools are drawn because runs of one tool are not independent.
    i = np.random.default_rng(0).integers(0, len(names), (draws, len(names)))
    d = 100 * (lb - la)[i].sum(axis=1) / l0[i].sum(axis=1)
    return 100 * (lb - la).sum() / l0.sum(), *np.quantile(d, [0.025, 0.975])


def alarm_table(info, rows, p, share=0.05, seed=0):
    """Faults caught when the riskiest share of runs is flagged, with a 95% range from resampling whole tools."""
    d = info[rows].reset_index(drop=True)
    rng, out = np.random.default_rng(seed), []
    for k, name in enumerate(FAULTS, 1):
        # Flag the runs with the highest predicted risk of this fault.
        flagged = p[:, k] >= np.quantile(p[:, k], 1 - share)
        for subset, keep in (("all faults", np.ones(len(d), bool)), ("out of the blue", d["quiet"].to_numpy())):
            hit = keep & (d["y"] == k).to_numpy()
            # One row per fault. It is caught if at least one of its runs is flagged.
            ev = pd.DataFrame({"tool": d["tool"], "event": d["event"], "flag": flagged})[hit].groupby(["tool", "event"])["flag"].max()
            if len(ev) == 0:
                out.append([name, subset, 0, np.nan, ""])
                continue
            by_tool = ev.groupby(level="tool").agg(["sum", "size"]).to_numpy(float)
            draw = by_tool[rng.integers(0, len(by_tool), (2000, len(by_tool)))].sum(axis=1)
            lo, hi = np.quantile(100 * draw[:, 0] / draw[:, 1], [0.025, 0.975])
            out.append([name, subset, len(ev), 100 * ev.mean(), f"{lo:.0f} to {hi:.0f}" if len(by_tool) >= 3 else "too few tools"])
    return pd.DataFrame(out, columns=["fault", "which faults", "faults", "caught (%)", "range (%)"]).set_index(["fault", "which faults"]).round(0)


def false_alarm_at(p, hit, clean, tools):
    """For each fault run: share of its own tool's faultless runs that got a higher risk (ties count half)."""
    out = np.empty(hit.sum())
    for t in np.unique(tools[hit]):
        # s = sorted risks of this tool's faultless runs. searchsorted counts how many are below each fault run's risk.
        # The average of "left" and "right" counts equal risks as half. 1 minus this share is the share with a higher risk.
        s, mine = np.sort(p[clean & (tools == t)]), tools[hit] == t
        x = p[hit][mine]
        out[mine] = 1 - (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / 2 / len(s)
    return out


def tool_ranges(p, hit, clean, tools, draws=2000):
    """95% ranges of ROC-AUC (all tools) and same-tool AUC from resampling whole tools."""
    # wins[i, j]: number of pairs (fault run on tool i, faultless run on tool j) in which the fault run got the higher risk.
    # Once this table exists, the AUC of any set of tools is a sum over it, which avoids scoring the runs again for every draw.
    names_ = np.unique(tools)
    wins = np.zeros((len(names_), len(names_)))              # fault runs on tool i against faultless runs on tool j
    for j, t in enumerate(names_):
        s = np.sort(p[clean & (tools == t)])
        x = (np.searchsorted(s, p[hit], "left") + np.searchsorted(s, p[hit], "right")) / 2
        wins[:, j] = [x[tools[hit] == u].sum() for u in names_]
    # Fault runs (n1) and faultless runs (n0) of each tool. c = how many times each tool is drawn in each repeat.
    n1, n0 = (np.array([(m & (tools == t)).sum() for t in names_], float) for m in (hit, clean))
    c = np.random.default_rng(0).multinomial(len(names_), np.full(len(names_), 1 / len(names_)), draws)
    # Skip draws without any fault. "everywhere" uses all pairs of tools, "within" only pairs from the same tool (the diagonal).
    c = c[(c @ n1) > 0]
    everywhere = np.einsum("di,ij,dj->d", c, wins, c) / ((c @ n1) * (c @ n0))
    within = (c @ (np.diag(wins) / n0)) / (c @ n1)
    return np.quantile(everywhere, [0.025, 0.975]), np.quantile(within, [0.025, 0.975])


def score_table(p, info, score, fit, models, flag=0.05):
    """Scores of each model on the `score` runs. p holds the predictions by (fault, model); `fit` runs give the past rates."""
    # base = each tool's past fault rate, which the models have to beat.
    y, tools, quiet = (info.loc[score, c].to_numpy() for c in ("y", "tool", "quiet"))
    base, clean, rows = baseline(info, fit, score), y == 0, []
    for k, f in enumerate(FAULTS, 1):
        hit = y == k
        for name in models:
            q = p[f, name]
            # For each fault run, the share of its own tool's faultless runs rated riskier. 1 minus the average is the same-tool AUC.
            fa = false_alarm_at(q, hit, clean, tools)
            blue = quiet[hit]
            a, b = tool_ranges(q, hit, clean, tools)
            rows.append({"fault": f"{f} ({hit.sum()})", "model": name,
                         "ROC-AUC, all tools": f"{roc_auc_score(hit[hit | clean], q[hit | clean]):.2f} ({a[0]:.2f} to {a[1]:.2f})",
                         "same-tool AUC": f"{1 - fa.mean():.2f} ({b[0]:.2f} to {b[1]:.2f})",
                         "repeats": f"{1 - fa[~blue].mean():.2f} ({(~blue).sum()})", "out of the blue": f"{1 - fa[blue].mean():.2f} ({blue.sum()})",
                         f"caught at {flag:.0%}": f"{(q >= np.quantile(q, 1 - flag))[hit].sum()} of {hit.sum()}",
                         "improvement over past rate (%)": round(100 * (1 - cost(hit, q).mean() / cost(hit, base[:, k]).mean()), 1)})
    return pd.DataFrame(rows).set_index(["fault", "model"])
