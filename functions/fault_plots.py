"""Stacked sensor traces around one fault, in the style of Figure 2 of the TCS paper (PHM 2018)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyarrow import csv

from functions.settings import EXPLORE_COLOR, HOUR, ROOT, TRAIN

TRACES = {"IONGAUGEPRESSURE": "Chamber pressure", "ETCHBEAMVOLTAGE": "Beam voltage", "ETCHBEAMCURRENT": "Beam current",
          "ETCHSUPPRESSORVOLTAGE": "Suppressor voltage", "ETCHSUPPRESSORCURRENT": "Suppressor current",
          "FLOWCOOLFLOWRATE": "Helium flow rate", "FLOWCOOLPRESSURE": "Helium pressure",
          "ETCHGASCHANNEL1READBACK": "Argon flow, source", "ETCHPBNGASREADBACK": "Argon flow, neutralizer"}
MODEL_RUNS = 20                                              # the longest look back of the sensor features
CUT = 600                                                    # pauses longer than this many seconds are left out of the time axis
NOTE = "#D62728"                                             # color of the notes


def runs_before(tool, at, n, own=False):
    """The n runs before the run in which the fault was logged. `back` counts them: 1 = the last run before it.
    own=True adds the run with the fault as 0.

    Seconds are from the fault. Runs are the same ones the models use. A run ends at the latest when the next one starts.
    """
    r = pd.read_parquet(ROOT / "derived" / "model_inputs" / f"{tool}_wafers.parquet", columns=["t0", "t1"])
    # The run in which the fault was logged is the last one that started at or before the fault.
    i = r["t0"].searchsorted(at, side="right") - 1            # the run in which the fault was logged
    end = np.minimum(r["t1"], r["t0"].shift(-1).fillna(np.inf))
    keep = slice(i - n, i + own)
    return pd.DataFrame({"back": range(n, -own, -1), "start": r["t0"].iloc[keep].to_numpy() - at, "end": end.iloc[keep].to_numpy() - at})


def readings_around(tool, at, before, after):
    """Every reading of one tool from `before` seconds before a fault to `after` seconds after it. Second 0 = fault logged."""
    cols = csv.ConvertOptions(include_columns=["time", *TRACES])
    # Read only the needed columns of the raw file, then keep the readings around the fault.
    d = csv.read_csv(TRAIN / f"{tool}_DC_train.csv", convert_options=cols).to_pandas()
    d = d[d["time"].between(at - before, at + after)].sort_values("time")
    return d.assign(second=d["time"] - at).reset_index(drop=True)


def faults_around(tool, at, before, after):
    """Every fault logged in the same window, with its type."""
    f = pd.read_parquet(ROOT / "derived" / "faults.parquet")
    f = f[(f["tool"] == tool) & f["time"].between(at - before, at + after)]
    return f.assign(second=f["time"] - at)[["fault", "second"]].reset_index(drop=True)


def cut_pauses(second, longest=CUT):
    """Where each second goes on an axis in hours that leaves out pauses over `longest` seconds, and those pauses (start, end). The fault stays at 0."""
    # k = positions of the long pauses. knots = the times where a stretch of readings or a pause begins or ends.
    # Setting the length of the pauses to 0 and adding up the rest gives each knot its place on the shortened axis.
    step = np.diff(second)
    k = np.flatnonzero(step > longest)
    knots = np.r_[second[0], np.column_stack([second[k], second[k + 1]]).ravel(), second[-1]]
    length = np.diff(knots)
    length[1::2] = 0                                         # every other stretch is a pause
    place = np.r_[0, np.cumsum(length)]
    zero = np.interp(0, knots, place)
    return lambda t: (np.interp(t, knots, place) - zero) / HOUR, np.column_stack([second[k], second[k + 1]])


def fault_figure(d, faults, title, runs=None, notes=(), longest_gap=60, true_scale=False, zoom=None):
    """One panel per signal, all sharing the time axis. The top panel marks each logged fault and its type.

    runs: table from runs_before, drawn as a strip under the faults.
    notes: (signal, text, (x, y) of the arrow tip, (x, y) of the text center), x in seconds from the fault.
    Lines are broken where readings are more than `longest_gap` seconds apart. Pauses over CUT seconds take no space: a dashed line marks each one.
    true_scale=True keeps every pause at its real length instead, and joins the readings on both sides of a gap with a thin line.
    zoom: (signal, low, high) adds a panel under that signal showing only values from low to high. Notes can point to it as "zoom".
    """
    # Names of the panels from top to bottom: faults, runs (if given), then one per signal, with the zoomed panel under its own signal.
    strip = runs is not None
    names = ["fault", *(["runs"] if strip else []), *TRACES]
    drawn = list(TRACES)
    if zoom:
        drawn.insert(drawn.index(zoom[0]) + 1, "zoom")
        names.insert(names.index(zoom[0]) + 1, "zoom")
    fig, axes = plt.subplots(len(names), 1, figsize=(12 if strip else 10, 9.5 if strip else 9), sharex=True, layout="constrained",
                             height_ratios=[0.8 if n == "runs" else 1 for n in names])
    fig.get_layout_engine().set(h_pad=0.03, hspace=0)
    panel = dict(zip(names, axes))
    second = d["second"].to_numpy(float)
    # place() turns seconds from the fault into a position on the time axis in hours.
    place, pauses = cut_pauses(second, np.inf if true_scale else CUT)
    shown = place(second)

    # Top panel: one vertical line per logged fault, with its type.
    ax = panel["fault"]
    ax.plot(shown[[0, -1]], [0, 0], color="0.4", lw=1)
    previous = -np.inf
    for fault, real, x in zip(faults["fault"], faults["second"] / HOUR, place(faults["second"])):
        name = fault.capitalize() + (f" ({abs(real):.1f} h before)" if abs(real - x) > 0.05 else "")     # real time, if a pause was left out
        ax.vlines(x, 0, 1, color=EXPLORE_COLOR[fault], lw=2)
        near = x - previous < 0.1 * np.ptp(shown)            # label on the right if the left side is taken
        ax.annotate(name, (x, 0.88), (5 if near else -5, 0), textcoords="offset points", ha="left" if near else "right",
                    va="center", color=EXPLORE_COLOR[fault], fontweight="bold", annotation_clip=False,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        previous = x
    ax.set_yticks([0, 1])
    ax.set_ylabel("Fault logged")
    ax.set_title(title)

    if strip:
        # Strip of runs: one bar per run. Red = the run with the fault, dark = runs the model uses, light = older runs.
        ax = panel["runs"]
        a, b = place(runs["start"]), place(runs["end"])
        shade = np.select([runs["back"] == 0, runs["back"] <= MODEL_RUNS], [NOTE, "0.35"], "0.75")
        ax.barh([0.3] * len(runs), b - a, left=a, height=0.6, color=shade, edgecolor="white", lw=0 if true_scale else 0.8)
        for k, x in zip(runs["back"], (a + b) / 2):
            if k % 5 == 0 or k == 1:
                ax.text(x, 0.68, k, ha="center", va="bottom", fontsize=8)
        ax.set(ylim=(0, 1.1), yticks=[], ylabel=f"Runs before the fault\n(dark: the {MODEL_RUNS} the model uses)")

    # Signal panels. A blank value (NaN) is inserted at each gap in the readings, because matplotlib breaks a line at a blank.
    color = dict(zip(TRACES, plt.get_cmap("tab10").colors[1:]))
    gap = np.flatnonzero(np.diff(second, prepend=second[0]) > longest_gap)
    for key in drawn:
        ax, signal = panel[key], zoom[0] if key == "zoom" else key
        ax.plot(np.insert(shown, gap, np.nan), np.insert(d[signal].to_numpy(float), gap, np.nan), color=color[signal], lw=1)
        if true_scale:                                       # thin lines where there are no readings
            y = d[signal].to_numpy(float)
            ax.plot([shown[gap - 1], shown[gap]], [y[gap - 1], y[gap]], color=color[signal], lw=0.4, alpha=0.7)
        ax.locator_params(axis="y", nbins=3)
        if key == "zoom":
            ax.set(ylim=zoom[1:], ylabel=f"{TRACES[signal]},\nzoomed in")
        else:
            ax.margins(y=0.12)
            ax.set_ylabel(TRACES[signal])

    # Same style for all panels, with dotted lines at the faults and dashed lines at the pauses left out.
    for ax in axes:
        ax.yaxis.label.set(rotation=0, ha="right", va="center")
        ax.yaxis.labelpad = 8
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
        for x in place(faults["second"]):
            ax.axvline(x, color="0.45", lw=0.8, ls=":", zorder=0)
        for a, _ in pauses:
            ax.axvline(place(a), color="0.35", lw=1, ls=(0, (4, 3)), zorder=0)
    for a, b in pauses:
        panel["fault"].annotate(f"{(b - a) / HOUR:.1f} h\npause", (place(a), 0.4), (3, 0), textcoords="offset points", va="center", fontsize=7.5, color="0.25")
    fig.align_ylabels(axes)
    axes[-1].spines["bottom"].set_visible(True)
    axes[-1].tick_params(axis="x", length=4)
    # Say below the axis how pauses are shown, because this differs between the figures.
    extra = ""
    if len(pauses):
        extra = f", not counting pauses over {CUT // 60} minutes (dashed lines, with their real length)"
    elif true_scale and len(gap):
        extra = ". Thin lines: no readings"
    axes[-1].set_xlabel("Hours from the fault (0 = fault logged)" + extra)
    axes[-1].set_xlim(shown[0], shown[-1])

    # Notes: text with an arrow to the point it describes.
    for signal, text, tip, where in notes:
        panel[signal].annotate(text, (tip[0] / HOUR, tip[1]), (where[0] / HOUR, where[1]), color=NOTE, fontsize=9, fontweight="bold", va="center", ha="center",
                               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, arrowprops={"arrowstyle": "-|>", "color": NOTE, "lw": 1})
    return fig
