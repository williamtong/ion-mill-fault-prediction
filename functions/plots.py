"""Figures used by more than one notebook.

p holds the predictions. In roc_figure and histogram_figure it is a dictionary: p[fault, model name] = one probability per scored run.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_auc_score, roc_curve

from .models import false_alarm_at
from .settings import COLOR, FAULTS, STYLE


def alarm_plot(info, rows, p, title, horizon_hours=None):
    """Faults caught against the share of runs flagged."""
    d = info[rows].reset_index(drop=True)
    shares = np.linspace(0, 0.3, 61)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (subset, keep) in zip(axes, (("All faults", np.ones(len(d), bool)), ("Out of the blue", d["quiet"].to_numpy()))):
        for k, name in enumerate(FAULTS, 1):
            hit = keep & (d["y"] == k).to_numpy()
            if hit.any():
                # Share of all runs that must be flagged before this run is flagged too. The riskiest run has the smallest share.
                rank = pd.Series(-p[:, k]).rank(pct=True, method="max")[hit]
                # A fault is caught as soon as the first of its runs is flagged.
                first = rank.groupby(d["event"][hit]).min()
                ax.plot(100 * shares, [100 * (first <= x).mean() for x in shares], color=COLOR[name], ls=STYLE[name], lw=2,
                        label=f"{name} ({len(first)} faults)")
        # Diagonal: flagging x% of the runs at random would catch about x% of the faults.
        ax.plot([0, 30], [0, 30], color="0.6", lw=1, label="flagging at random" if horizon_hours is None else "equal shares")
        ax.set(xlabel="Share of wafer runs flagged (%)", title=subset)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, fontsize=9)
    axes[0].set(ylabel="Faults caught (%)", ylim=(-2, 102))
    fig.suptitle(title)
    plt.show()


def roc_figure(p, info, score, title, models):
    """ROC curves over all tools (top) and inside each tool (bottom)."""
    y, tools = info.loc[score, "y"].to_numpy(), info.loc[score, "tool"].to_numpy()
    clean = y == 0
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8), sharex=True, sharey=True, layout="constrained")
    for j, f in enumerate(FAULTS):
        hit = y == j + 1
        for name, ls in zip(models, ("-", "--")):
            q, keep = p[f, name], hit | clean
            # Top row: fault runs against the faultless runs of all tools. x = false alarms, c = faults caught.
            x, c, _ = roc_curve(hit[keep], q[keep], drop_intermediate=False)
            axes[0, j].plot(100 * x, 100 * c, color=COLOR[f], ls=ls, lw=2, label=f"{name}: AUC = {roc_auc_score(hit[keep], q[keep]):.2f}")
            # Bottom row: each fault run is compared only with its own tool's faultless runs. fa = the false alarm rate at which it is
            # caught. In order from low to high, the curve goes up by one fault at each value, and the area under it is the same-tool AUC.
            fa = np.sort(false_alarm_at(q, hit, clean, tools))
            axes[1, j].step(100 * np.r_[0, fa, 1], 100 * np.r_[0, np.arange(1, len(fa) + 1), len(fa)] / len(fa), where="post",
                            color=COLOR[f], ls=ls, lw=2, label=f"{name}: AUC = {1 - fa.mean():.2f}")
        axes[0, j].set_title(f"{f.capitalize()}, all tools ({hit.sum()} faults)")
        axes[1, j].set_title(f"{f.capitalize()}, same tool")
    for ax in axes.flat:
        ax.plot([0, 100], [0, 100], color="0.6", lw=1, label="AUC = 0.50")
        ax.set(xlim=(-2, 102), ylim=(-2, 102))
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=9)
    fig.supxlabel("False alarms (% of faultless runs falsely predicted as faults)")
    fig.supylabel("Faults caught (% of faults correctly predicted)")
    fig.suptitle(title + ". Fault = logged before the next run starts")
    plt.show()


def histogram_figure(p, info, score, title, models):
    """Predicted probabilities of runs with and without the fault."""
    y = info.loc[score, "y"].to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6), layout="constrained")
    for row, name in zip(axes, models):
        for k, (ax, f) in enumerate(zip(row, FAULTS), 1):
            # Faults are rare, so most probabilities are far below 1%. A log scale spreads them out.
            x, hit = np.log10(100 * np.clip(p[f, name], 1e-7, 1)), y == k
            bins = np.linspace(x.min(), x.max(), 31)
            for rows, color, label in ((y == 0, "0.7", f"faultless ({(y == 0).sum():,} runs)"), (hit, COLOR[f], f"fault ({hit.sum()} runs)")):
                ax.hist(x[rows], bins=bins, density=True, color=color, alpha=0.5, label=label)
            ax.xaxis.set_major_locator(plt.MultipleLocator(1))
            # The axis holds log10 of the percentage. The labels turn it back into a percentage.
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{10 ** v:g}%"))
            ax.set_title(f"{f.capitalize()}, {name}")
            # Leave room for the legend above the bars.
            ax.set_ylim(0, 1.35 * ax.get_ylim()[1])
            ax.legend(loc="upper left", fontsize=8.5)
    fig.supxlabel("Predicted probability of a fault (log scale)")
    fig.supylabel("Density (each group's area = 1)")
    fig.suptitle(title)
    plt.show()
