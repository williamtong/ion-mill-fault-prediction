"""Condense each tool's raw 4 second readings into one row per wafer run.

The raw files are too large to load all at once, so each one is read in pieces of 400,000 rows. Every piece is summarized,
then the pieces are combined. A run can be split over two pieces, so the pieces keep sums, minimums and maximums,
which can be combined exactly. Averages and standard deviations are calculated at the end.

The model notebooks do not use this table: they use summarize() in functions/featurize.py. This one is for exploring the data.

Input : train/*_DC_train.csv, train/train_faults/*.csv
Output: derived/runs/<tool>.parquet, derived/faults.parquet
Run   : .venv/bin/python scripts/01_build_runs.py
"""
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "derived" / "runs"
# A run is identified by these four columns together.
KEY = ["runnum", "stage", "Lot", "recipe"]
COUNTERS = ["ETCHSOURCEUSAGE", "ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER"]
SIGNALS = ["IONGAUGEPRESSURE", "ETCHBEAMVOLTAGE", "ETCHBEAMCURRENT", "ETCHSUPPRESSORVOLTAGE",
           "ETCHSUPPRESSORCURRENT", "FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE", "ETCHGASCHANNEL1READBACK",
           "ETCHPBNGASREADBACK", "FIXTURETILTANGLE", "ROTATIONSPEED", "ACTUALROTATIONANGLE",
           "ACTUALSTEPDURATION"]
SHORT = {"FlowCool Pressure Dropped Below Limit": "low",
         "Flowcool Pressure Too High Check Flowcool Pump": "high",
         "Flowcool Pressure Too High Check Flowcool Pump [NoWaferID]": "high",
         "Flowcool leak": "leak"}


def build(tool):
    """Summarize one tool and save the result. Skips a tool that is already done. Returns the tool name and its number of runs."""
    out = OUT / f"{tool}.parquet"
    if out.exists():
        return tool, "already built"
    cols = SIGNALS + COUNTERS
    parts = []
    reader = pd.read_csv(ROOT / "train" / f"{tool}_DC_train.csv", chunksize=400_000,
                         usecols=["time"] + KEY + cols, dtype={c: "float32" for c in cols})
    for ch in reader:
        # Sums of many values need the extra digits of float64.
        ch[cols] = ch[cols].astype("float64")
        # Squares are needed for the standard deviation below.
        for s in SIGNALS:
            ch[s + "_sq"] = ch[s] ** 2
        g = ch.groupby(KEY, sort=False)
        a = g[cols + [s + "_sq" for s in SIGNALS]].sum()
        a.columns = [c + "_sum" for c in a.columns]
        mn, mx, la = g[SIGNALS].min(), g[SIGNALS].max(), g[["FLOWCOOLPRESSURE", "FLOWCOOLFLOWRATE"]].last()
        a = a.join(mn.add_suffix("_min")).join(mx.add_suffix("_max")).join(la.add_suffix("_last"))
        # n = number of readings, t0 and t1 = first and last time.
        a["n"], a["t0"], a["t1"] = g.size(), g["time"].min(), g["time"].max()
        parts.append(a)
    a = pd.concat(parts)

    # How to combine the pieces of one run, by the ending of the column name.
    def how(c):
        if c.endswith("_min") or c == "t0": return "min"
        if c.endswith("_max") or c == "t1": return "max"
        return "last" if c.endswith("_last") else "sum"
    a = a.groupby(level=KEY, sort=False).agg({c: how(c) for c in a}).reset_index()
    for c in cols:
        a[c + "_mean"] = a[c + "_sum"] / a["n"]
    # Standard deviation = square root of (average of the squares minus square of the average).
    # clip() removes tiny negative values caused by rounding.
    for s in SIGNALS:
        a[s + "_std"] = np.sqrt((a[s + "_sq_sum"] / a["n"] - a[s + "_mean"] ** 2).clip(lower=0))
    a = a.drop(columns=[c for c in a if c.endswith("_sum")]).sort_values("t0", kind="stable")
    a.insert(0, "tool", tool)
    a.to_parquet(out, index=False)
    return tool, len(a)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # Fault logs of all tools in one table, with short names and exact repeats removed.
    f = pd.concat([pd.read_csv(p)[["time", "fault_name"]].assign(tool=p.name[:6])
                   for p in sorted((ROOT / "train" / "train_faults").glob("*.csv"))])
    f["fault"] = f["fault_name"].map(SHORT)
    assert f["fault"].notna().all()
    f = f[["tool", "time", "fault"]].drop_duplicates().sort_values(["tool", "time"])
    f.to_parquet(ROOT / "derived" / "faults.parquet", index=False)
    print("unique faults", f["fault"].value_counts().to_dict(), flush=True)
    tools = sorted(p.name[:6] for p in (ROOT / "train").glob("*_DC_train.csv"))
    # Four tools at a time. Each result is printed as soon as it is ready.
    with Pool(4) as pool:
        for r in pool.imap_unordered(build, tools):
            print(*r, flush=True)
    print("DONE", flush=True)
