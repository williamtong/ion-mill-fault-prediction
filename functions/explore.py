"""Explore the data around faults (notebooks 01 and 01b). Not for features: some functions use what happened after a run started."""
import warnings

import numpy as np
import pandas as pd
from pyarrow import csv

from .settings import DAY, HOUR, TRAIN

SIGNALS = {"FLOWCOOLPRESSURE": "Flowcool pressure", "FLOWCOOLFLOWRATE": "Helium flow", "IONGAUGEPRESSURE": "Chamber pressure"}
N_RUNS = 50                                                 # runs to look at before each high
BLOCKS = np.arange(-N_RUNS, 0, 5)                           # average over 5 runs at a time to steady the lines


def rate_so_far(runs, faults, tool, fault):
    """Past faults per operating hour when each run starts."""
    # Same formula as the feature history_log_rate in featurize.py, but without the log.
    r = runs[runs["tool"] == tool].sort_values("t0")
    hours = r["n"] * 4 / 3600                                  # readings are 4 seconds apart
    hours_before = hours.cumsum() - hours
    times = faults.loc[(faults["tool"] == tool) & (faults["fault"] == fault), "time"].sort_values()
    return (np.searchsorted(times, r["t0"]) + 0.5) / (hours_before + 500)


def hour_before(tool, faults):
    """Rank of each signal in 5 minute bins, for the hour before each fault and before random faultless times."""
    cols = csv.ConvertOptions(include_columns=["time", "recipe", "recipe_step", *SIGNALS])
    d = csv.read_csv(TRAIN / f"{tool}_DC_train.csv", convert_options=cols).to_pandas()
    end = d["time"].iloc[0] + 0.6 * (d["time"].iloc[-1] - d["time"].iloc[0])          # training period only
    d = d[d["time"] <= end]
    t = d["time"].to_numpy(float)
    assert (np.diff(t) >= 0).all()
    # Rank each reading among all readings of the same recipe and step on this tool: 0 = lowest, 50 = usual, 100 = highest.
    # Raw values can't be averaged over faults, because every recipe step has its own normal level.
    rank = 100 * d.groupby(["recipe", d["recipe_step"].fillna(-1)])[list(SIGNALS)].rank(pct=True)

    # One row per fault. It is "out of the blue" if the previous fault of any type was more than 24 hours earlier, or there was none.
    f = faults[faults["tool"] == tool]
    q = f["time"].to_numpy(float)
    events = pd.DataFrame({"at": q, "fault": f["fault"].to_numpy(), "out of the blue": ~(np.diff(q, prepend=np.nan) <= DAY)})
    events = events[events["at"] <= end]

    c = np.random.default_rng(0).choice(t[t > t[0] + HOUR], 4000)                      # random faultless times
    # Keep random times that are more than 24 hours from any fault and have at least 100 readings in the hour before. At most 300 per tool.
    j = np.searchsorted(q, c)
    far = (np.r_[q, np.inf][j] - c > DAY) & (c - np.r_[-np.inf, q][j] > DAY)
    enough = np.searchsorted(t, c) - np.searchsorted(t, c - HOUR) >= 100
    c = c[far & enough][:300]
    events = pd.concat([events, pd.DataFrame({"at": c, "fault": "faultless", "out of the blue": True})], ignore_index=True)

    # For every fault and every faultless time: average rank in each 5 minute bin of the hour before it.
    out = []
    for i, e in events.iterrows():
        a, b = np.searchsorted(t, e["at"] - HOUR), np.searchsorted(t, e["at"], side="right")
        if b - a >= 100:
            minute = np.minimum((t[a:b] - e["at"]) // 300 * 5 + 2.5, -2.5)             # 5 minute bins
            w = rank.iloc[a:b].groupby(minute).mean().rename_axis("minute").reset_index()
            out.append(w.assign(tool=tool, event=f"{tool}_{i}", fault=e["fault"], blue=e["out of the blue"]))
    return pd.concat(out)


def tool_range(d, value, n=1000, seed=0):
    """Average over faults, and its 95% range from resampling whole tools."""
    # Sum and number of values per tool. Each draw picks whole tools with repeats, and takes the average over the tools drawn.
    g = d.dropna(subset=[value]).groupby("tool")[value].agg(["sum", "size"]).to_numpy(float)
    draw = g[np.random.default_rng(seed).integers(0, len(g), (n, len(g)))].sum(axis=1)
    return g[:, 0].sum() / g[:, 1].sum(), *np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])


def curve(d, value):
    """Average and 95% range for every 5 minute bin, one row per bin."""
    return pd.DataFrame({m: tool_range(g, value) for m, g in d.groupby("minute")}, index=["mean", "lo", "hi"]).T


def pressure_by_run(tool):
    """Flowcool pressure rank of each run, with helium on and shortly after it turns off."""
    cols = csv.ConvertOptions(include_columns=["time", "Lot", "runnum", "recipe", "recipe_step", "FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE"])
    d = csv.read_csv(TRAIN / f"{tool}_DC_train.csv", convert_options=cols).to_pandas()
    record_end = d["time"].iloc[0] + 0.6 * (d["time"].iloc[-1] - d["time"].iloc[0])   # training period only
    d = d[d["time"] <= record_end].copy()
    d["recipe_step"] = d["recipe_step"].fillna(-1)
    d["run"] = (d[["Lot", "runnum", "recipe"]] != d[["Lot", "runnum", "recipe"]].shift()).any(axis=1).cumsum()
    # Helium is "on" when the flow is more than halfway from its lowest level (0.5% quantile) to its median.
    flow = d["FLOWCOOLFLOWRATE"]
    low, usual = flow.quantile(0.005), flow.median()
    d["on"] = flow > low + 0.5 * (usual - low)
    # A switch is a change between on and off. A change across a pause in the recording does not count, because its exact time is unknown.
    pause = d["time"].diff() > 60
    switch = (d["on"] != d["on"].shift()) & ~pause
    since = d["time"] - d["time"].where(switch | pause).ffill()                       # seconds since the last switch
    after_switch = switch.astype(float).where(switch | pause).ffill() == 1            # not after a pause in recording
    # Readings to use: helium on for at least 20 seconds, or off for 20 to 40 seconds.
    use_on = d["on"] & (since >= 20)
    use_off = ~d["on"] & after_switch & since.between(20, 40)
    # With helium off, pressure falls quickly, so readings are only ranked against others taken equally long after the switch.
    d["seconds"] = np.where(use_off, since // 4, -1)
    use = use_on | use_off
    d["rank"] = 100 * d[use].groupby(["recipe", "recipe_step", "on", "seconds"])["FLOWCOOLPRESSURE"].rank(pct=True)
    runs = d.groupby("run").agg(t0=("time", "first"), t1=("time", "last"))
    for chosen, name in ((use_on, "on"), (use_off, "off")):
        g = d[chosen].groupby("run")["rank"].agg(["mean", "size"])
        runs[name] = g["mean"].where(g["size"] >= 3)        # at least 3 readings
    return runs.reset_index(drop=True).assign(tool=tool, record_end=record_end)


def in_blocks(d, state):
    """Average rank in blocks of 5 runs, one row per stretch of 50 runs. Columns are the middle run of each block."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # blocks with no level stay blank
        m = np.nanmean(np.stack(d[state]).reshape(len(d), -1, 5), axis=2)
    return pd.DataFrame(m, columns=BLOCKS + 2).assign(tool=d["tool"].to_numpy())


def block_curve(d, state):
    """Average and 95% range for every block of 5 runs, one row per block."""
    b = in_blocks(d, state)
    return pd.DataFrame({c: tool_range(b, c) for c in BLOCKS + 2}, index=["mean", "lo", "hi"]).T


def change(d, state):
    """Average of the last 10 runs minus the first 20."""
    x = np.stack(d[state])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.Series(np.nanmean(x[:, -10:], axis=1) - np.nanmean(x[:, :20], axis=1), index=d.index)


def stop_after(d, run_pressure):
    """Hours from the end of the stretch's last run to the start of the next run on that tool."""
    # at = end of the stretch's last run for faultless stretches, and the time of the fault for highs.
    out = pd.Series(np.nan, index=d.index)
    for tool, g in d.groupby("tool"):
        r = run_pressure[run_pressure["tool"] == tool]
        t0, t1 = r["t0"].to_numpy(float), r["t1"].to_numpy(float)
        k = np.searchsorted(t1, g["at"], side="right")      # runs finished by then
        out[g.index] = (np.r_[t0, np.nan][k] - t1[k - 1]) / HOUR
    return out
