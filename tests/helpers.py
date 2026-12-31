"""Small made-up tool records, so the tests run without the challenge data."""
import numpy as np
import pandas as pd

from functions.settings import COUNTERS, HOUR, SIGNALS, STATS


def make_tool(runs=120, seed=0):
    """Run summaries, step summaries and fault log of one made-up tool, in the format build_features() expects."""
    rng = np.random.default_rng(seed)
    readings = rng.integers(200, 400, runs)
    length = readings * 4.0                                   # one reading every 4 seconds
    t0 = np.r_[0, np.cumsum(length + 600)[:-1]]               # 10 minutes between runs
    w = pd.DataFrame({"w": np.arange(runs), "t0": t0, "t1": t0 + length - 4, "readings": readings,
                      "Lot": np.arange(runs), "runnum": np.arange(runs) // 5, "stage": np.arange(runs) % 5 + 1,
                      "recipe": np.arange(runs) % 2})
    for c in COUNTERS:
        w[c] = np.arange(runs) * 0.01
    # Two recipe steps per run, with random sensor values.
    s = pd.DataFrame({"w": np.repeat(np.arange(runs), 2), "step": np.tile([1, 2], runs)})
    s["recipe"] = w["recipe"].to_numpy()[s["w"]]
    s["t1"] = w["t1"].to_numpy()[s["w"]]
    for signal in SIGNALS.values():
        for stat in STATS:
            s[f"{signal}_{stat}"] = rng.normal(size=len(s))
    # One fault in the gap after each of these runs.
    after = np.array([10, 30, 55, 70, 90, 110])
    f = pd.DataFrame({"time": w["t1"].to_numpy()[after] + 60, "fault": ["low", "high", "leak", "low", "high", "leak"]})
    return w, s, f


def simple_runs(starts_in_hours):
    """Runs that start at the given hours and last half an hour each."""
    t0 = np.array(starts_in_hours, float) * HOUR
    return pd.DataFrame({"t0": t0, "t1": t0 + HOUR / 2})
