"""L1 feature selection, overlapping features, and naming PCA components.

L1 is a logistic regression that adds a price for the size of every weight. A feature that does not improve the fit enough
to be worth its price gets a weight of exactly 0, which removes it. A higher price keeps fewer features.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression


def fit_l1(rows, y, price):
    """L1 logistic regression. rows: standardized features, y: True for runs with the fault, price: strength of the L1 penalty."""
    return LogisticRegression(alpha=price, l1_ratio=1.0, max_iter=200).fit(rows, y)


def penalty_sum(y, p):
    """Total log loss: large when the model is confidently wrong."""
    # Keep the probabilities away from exactly 0 and 1, where the log is infinite.
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(np.log(p[y]).sum() + np.log(1 - p[~y]).sum())


def tool_groups(y, tools):
    """Put the tools into 5 groups, spreading the tools with this fault evenly."""
    # Faults per tool, in random order first (so ties are broken at random), then from most to fewest faults.
    n = pd.Series(y).groupby(tools).sum().sample(frac=1, random_state=0).sort_values(ascending=False, kind="stable")
    # Deal the tools out in turn: groups 0, 1, 2, 3, 4, 0, 1, and so on.
    return pd.Series(tools).map({t: i % 5 for i, t in enumerate(n.index)}).to_numpy()


def left_out_loss(rows, y, group, price, g):
    """Fit without tool group g, then score on it."""
    # a = runs to learn from, b = runs to score. No tool is in both, so the score is for tools the model has not seen.
    a, b = group != g, group == g
    return penalty_sum(y[b], fit_l1(rows[a], y[a], price).predict_proba(rows[b])[:, 1])


def number_kept(rows, y, price):
    """How many features keep a weight other than 0 at this price."""
    return int((fit_l1(rows, y, price).coef_ != 0).sum())


def choose_price(rows, y, tools, prices):
    """Highest L1 price that scores about as well as the best one on left out tools.

    Returns its position in prices, the position of the best one, and the losses (one row per price, one column per tool group).
    """
    group = tool_groups(y, tools)
    # Fit every price on every choice of 4 groups, in parallel. Result: one row per price, one column per left out group.
    losses = Parallel(n_jobs=4, prefer="threads")(delayed(left_out_loss)(rows, y, group, price, g) for price in prices for g in range(5))
    losses = np.array(losses).reshape(-1, 5)
    best = losses.sum(axis=1).argmin()
    # Extra loss of each price compared with the best one, group by group, and the standard error of its total.
    gap = losses - losses[best]
    error = gap.std(axis=1, ddof=1) * np.sqrt(5)
    # prices run from high to low, so the first one that passes gives the shortest list of features.
    # It passes if its extra loss is no larger than one standard error.
    pick = next(i for i in range(len(prices)) if i == best or gap[i].sum() <= error[i])
    return pick, best, losses


def overlapping_pairs(corr, cols, limit):
    """How many pairs of features have a correlation above the limit, ignoring sign."""
    # np.triu(c, 1) keeps the part above the diagonal, so each pair is counted once.
    c = corr.loc[cols, cols].abs().to_numpy()
    return int((np.triu(c, 1) > limit).sum())


def close_pairs(corr, cols, limit=0.8):
    """The pairs of features with a correlation above the limit, ignoring sign."""
    c = corr.loc[cols, cols].where(np.triu(np.ones((len(cols), len(cols)), bool), 1)).stack()
    return c[c.abs() > limit].sort_values(key=abs, ascending=False)


def vif(corr, cols):
    """Variance inflation factor: how much each feature overlaps with all the others together (1 = not at all)."""
    # The VIFs are the diagonal of the inverse of the correlation matrix. pinv also works if two features are exact copies.
    return pd.Series(np.diag(np.linalg.pinv(corr.loc[cols, cols].to_numpy())), index=cols)


def main_features(loadings, pc, most=5):
    """The features with the largest weights in one PCA component, with their signs."""
    w = loadings[pc]
    return ", ".join(("+" if w[n] > 0 else "-") + n.replace("_", " ").replace(" log ", " ") for n in w.abs().nlargest(most).index)
