"""Shutter features for every run, saved to derived/shutter_features.parquet.

One row per run, in the same order as the feature table from load_data() (tools sorted by name, runs by time).
Run load_data() first (notebooks/02a-1_logistic_l1.ipynb does this): its cached run table is used to check that the runs match.

FIXTURESHUTTERPOSITION has no official key. Meanings inferred from the data:
0 closed, 2 opening, 1 open, 3 closing, 255 unknown or no signal.

Every feature uses earlier runs only, never the run being predicted.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = "FIXTURESHUTTERPOSITION"
VOLTS = "ETCHBEAMVOLTAGE"
SECONDS = 4                                               # one reading every 4 seconds


def measure(tool):
    """What the shutter did in each run."""
    d = pd.read_csv(ROOT / "train" / f"{tool}_DC_train.csv", usecols=["time", "Lot", "runnum", "recipe", CODE, VOLTS],
                    dtype={CODE: "float32", VOLTS: "float32"})

    # True at each reading where the column differs from the one before.
    def changed(c):
        return d[c] != d[c].shift()
    run = (changed("Lot") | changed("runnum") | changed("recipe")).cumsum() - 1       # same runs as notebook 02
    code, volts = d[CODE], d[VOLTS]
    starts = changed(CODE) | (run != run.shift()) | (d["time"].diff() > 60)            # first reading of each stretch
    # Beam on = voltage more than halfway from "off" (the lowest level) to this tool's usual running level.
    off = volts.quantile(0.005)
    running = volts[volts > off + 0.1 * (volts.quantile(0.99) - off)].median()
    beam_on = volts > off + 0.5 * (running - off)

    # Count stretches, not readings: a slow opening gives several readings with code 2 but is one opening.
    openings = ((code == 2) & starts).groupby(run).sum()
    closings = ((code == 3) & starts).groupby(run).sum()
    return pd.DataFrame({
        "t0": d["time"].groupby(run).first(),
        "recipe": d["recipe"].groupby(run).first(),
        "openings": openings,
        "open_seconds": SECONDS * (code == 2).groupby(run).sum() / openings.replace(0, np.nan),     # per opening
        "close_seconds": SECONDS * (code == 3).groupby(run).sum() / closings.replace(0, np.nan),    # per closing
        # Time of the first opening in the run minus the time the beam first came on.
        "delay_seconds": d["time"].where(code == 2).groupby(run).min() - d["time"].where(beam_on).groupby(run).min(),
        "unknown": (code == 255).groupby(run).any(),
    }).reset_index(drop=True)


def features(m):
    """Compare each run with the previous 50 runs of its recipe, then look back over the last 1, 5 and 20 runs."""
    # Logs reduce the influence of very large values. A delay of 0 or less has no log and becomes blank.
    measures = {"openings": np.log1p(m["openings"].astype(float)), "open_seconds": m["open_seconds"],
                "close_seconds": m["close_seconds"], "delay": np.log(m["delay_seconds"].where(m["delay_seconds"] > 0))}
    X = {}
    for name, v in measures.items():
        # normal = median of the previous 50 runs of the same recipe (at least 10). d = difference from normal.
        normal = v.groupby(m["recipe"]).transform(lambda q: q.shift().rolling(50, min_periods=10).median())
        d = v - normal
        # shift() moves the values down by one run, so the run being predicted is never included.
        X[f"shutter_{name}_last"] = d.ffill(limit=5).shift()
        X[f"shutter_{name}_avg5"] = d.rolling(5, min_periods=1).mean().shift()
        X[f"shutter_{name}_avg20"] = d.rolling(20, min_periods=3).mean().shift()
    X["shutter_unknown_past20"] = m["unknown"].astype(float).rolling(20, min_periods=1).sum().shift()
    return pd.DataFrame(X).astype("float32")


def build(tool):
    """Shutter features of one tool, after checking that its runs are the same as in the model table."""
    m = measure(tool)
    runs = pd.read_parquet(ROOT / "derived" / "model_inputs" / f"{tool}_wafers.parquet")
    assert len(m) == len(runs) and np.array_equal(m["t0"], runs["t0"]), f"{tool}: runs do not match notebook 02"
    return features(m)


if __name__ == "__main__":
    tools = sorted(p.name[:6] for p in (ROOT / "train").glob("*_DC_train.csv"))
    with ProcessPoolExecutor(max_workers=5) as pool:
        X = pd.concat(pool.map(build, tools), ignore_index=True)
    X.to_parquet(ROOT / "derived" / "shutter_features.parquet", index=False)
    print(f"{len(X):,} runs on {len(tools)} tools, {X.shape[1]} shutter features")
