"""Read the raw files, summarize each run, build the features, label the runs and split them by time.

Order of the steps (load_data at the bottom runs them all):
1. summarize       raw readings of one tool -> one row per run, and one row per recipe step
2. load_faults     fault log of each tool
3. build_features  one row of 90 features per run, using only what was known before the run starts
4. make_labels     the answer for each run (none, low, high or leak) and its period (training, validation, final test)

Two operations appear many times:
- shift() moves a column down by one run, so each run sees the value of the run before it and never its own.
- np.searchsorted(times, t0, side="left") counts how many of the sorted times are before each run start t0.
"""
import warnings

import numpy as np
import pandas as pd

from .settings import CLASSES, COUNTERS, DAY, FAULTS, HOUR, ROOT, SENSOR_GROUPS, SHORT, SIGNALS, TOOLS


def summarize(tool):
    """Turn one tool's raw readings into one row per run and one row per recipe step."""
    ids = ["time", "Lot", "runnum", "stage", "recipe", "recipe_step"]
    d = pd.read_csv(ROOT / "train" / f"{tool}_DC_train.csv", usecols=ids + COUNTERS + list(SIGNALS),
                    dtype={c: "float32" for c in [*COUNTERS, *SIGNALS]})
    # Blank steps get the number -1, because a blank never equals another blank and would look like a change every time.
    d["recipe_step"] = d["recipe_step"].fillna(-1)

    # True at each reading where the column differs from the reading before it.
    def changed(c):
        return d[c] != d[c].shift()
    # A new run starts when the lot, the batch counter (runnum) or the recipe changes. cumsum() counts the starts, which numbers the runs.
    new_wafer = changed("Lot") | changed("runnum") | changed("recipe")
    d["w"] = new_wafer.cumsum() - 1
    # A new recipe step starts with a new run, a new step number, or after a pause of more than 60 seconds in the recording.
    d["s"] = (new_wafer | changed("recipe_step") | (d["time"].diff() > 60)).cumsum()

    # One row per run: first and last time, number of readings, identifiers, and the part counters at the end of the run.
    wafers = d.groupby("w").agg(t0=("time", "first"), t1=("time", "last"), readings=("time", "size"), Lot=("Lot", "first"),
                                runnum=("runnum", "first"), stage=("stage", "first"), recipe=("recipe", "first"),
                                **{c: (c, "last") for c in COUNTERS}).reset_index()

    # Keep only steady readings with the helium on. "Off" is the lowest level (0.5% quantile) and the median is the usual level.
    # Helium counts as on when the flow is more than halfway from off to usual.
    start, end = d.groupby("s")["time"].transform("min"), d.groupby("s")["time"].transform("max")
    flow = d["FLOWCOOLFLOWRATE"]
    off = flow.quantile(0.005)
    helium_on = flow > off + 0.5 * (flow.median() - off)
    # Leave out the first 60 seconds and the last 8 seconds of each step, where the signals are still changing.
    k = d[(d["time"] - start >= 60) & (end - d["time"] >= 8) & helium_on].copy()
    # Skip steps with fewer than 30 readings left (2 minutes).
    k = k[k.groupby("s")["time"].transform("size") >= 30]
    g = k["s"]
    # Fit a straight line to each signal in each step by least squares. x is the time in hours from the middle of the step
    # (its average time), and sxx is the sum of x squared.
    x = (k["time"] - k.groupby("s")["time"].transform("mean")) / HOUR
    sxx = (x ** 2).groupby(g).transform("sum")
    steps = k.groupby("s").agg(w=("w", "first"), recipe=("recipe", "first"), step=("recipe_step", "first"), t1=("time", "max"))
    for col, name in SIGNALS.items():
        y = k[col].astype("float64")
        mean = y.groupby(g).transform("mean")
        slope = (x * (y - mean)).groupby(g).transform("sum") / sxx
        # Distance of each reading from the line. Scatter, dip and spike all come from it, so a steady trend does not count as scatter.
        gap = y - mean - slope * x
        steps[f"{name}_mean"] = mean.groupby(g).first()
        steps[f"{name}_slope"] = slope.groupby(g).first()
        steps[f"{name}_scatter"] = gap.groupby(g).std()
        steps[f"{name}_dip"] = -gap.groupby(g).min()
        steps[f"{name}_spike"] = gap.groupby(g).max()
    return wafers, steps.reset_index(drop=True)


def load_runs(tools=TOOLS, verbose=False):
    """Run and step summaries of each tool. Built from the raw files the first time, then read from derived/model_inputs."""
    # Reading the raw files is slow, so the summaries are saved. Delete derived/model_inputs to build them again.
    cache = ROOT / "derived" / "model_inputs"
    cache.mkdir(parents=True, exist_ok=True)
    wafers, steps = {}, {}
    for i, tool in enumerate(tools, 1):
        fw, fs = cache / f"{tool}_wafers.parquet", cache / f"{tool}_steps.parquet"
        if not (fw.exists() and fs.exists()):
            a, b = summarize(tool)
            a.to_parquet(fw, index=False)
            b.to_parquet(fs, index=False)
        wafers[tool], steps[tool] = pd.read_parquet(fw), pd.read_parquet(fs)
        if verbose:
            print(f"{i:2d}/{len(tools)} {tool}: {len(wafers[tool]):,} wafer runs, {len(steps[tool]):,} steps")
    return wafers, steps


def load_faults(tools=TOOLS):
    """Fault log of each tool: time and low, high or leak, with exact repeats removed."""
    faults = {}
    for tool in tools:
        f = pd.read_csv(ROOT / "train" / "train_faults" / f"{tool}_train_fault_data.csv")
        # Stop if a log contains a fault name that is not in SHORT, so that no fault is lost without notice.
        f["fault"] = f["fault_name"].map(SHORT)
        assert f["fault"].notna().all()
        faults[tool] = f[["time", "fault"]].drop_duplicates().sort_values("time", ignore_index=True)
    return faults


def compare_with_past(s, col):
    """How unusual each step is: its deviation from the previous 50 runs of the same recipe step, divided by the typical deviation.

    0 = normal for this tool, recipe and step. -3 = well below normal. This makes different recipes and signals comparable.
    """
    key = [s["recipe"], s["step"]]

    # Median of the earlier rows with the same keys. shift() leaves out the current row. Blank until `least` earlier values exist.
    def past_median(v, keys, window, least):
        return v.groupby(keys).transform(lambda q: q.shift().rolling(window, min_periods=least).median())
    # Distance from normal, and the usual size of that distance.
    diff = s[col] - past_median(s[col], key, 50, 10)
    usual = past_median(diff.abs(), key, 50, 10)
    # The floor stops a very steady step from turning a tiny change into a huge score: the usual size is
    # never taken as less than a quarter of this tool's typical size over its last 2,000 steps of any recipe.
    floor = 0.25 * diff.abs().shift().rolling(2000, min_periods=50).median()
    # 1.4826 turns a median absolute deviation into a standard deviation, for data with a normal distribution.
    scale = 1.4826 * np.fmax(usual, floor)
    # 1e-6 avoids dividing by 0. Blank where there is not enough history. Extreme values are cut at -20 and 20.
    return (diff / (scale + 1e-6)).where(scale.notna()).clip(-20, 20)


def build_features(w, s, f):
    """The 90 features of one tool, from its runs w, steps s and faults f. Uses only what was known before each run starts."""
    X = {}
    t0 = w["t0"].to_numpy(float)
    t1 = w["t1"].to_numpy(float)
    # Two clocks: calendar time (seconds) and operating hours, which only count time with readings (one every 4 seconds).
    hours = w["readings"].to_numpy() * 4 / HOUR
    op_end = np.cumsum(hours)
    op_start = op_end - hours                         # operating hours when each wafer starts
    # The two arrays below pair the start and end of every run on both clocks, so np.interp can convert any calendar time
    # to operating hours. The extra second keeps the times increasing for a run with a single reading.
    clock_t = np.column_stack([t0, t1 + 1]).ravel()   # maps calendar time to operating hours
    clock_h = np.column_stack([op_start, op_end]).ravel()

    # history
    # Time and type of the most recent fault so far, updated inside the loop. Before any fault: minus infinity and "none".
    last_time = np.full(len(w), -np.inf)
    last_type = np.array(["none"] * len(w), dtype=object)
    for k in FAULTS:
        # q = times of this fault type. n = how many of them each run already has behind it.
        q = f.loc[f["fault"] == k, "time"].to_numpy(float)
        n = np.searchsorted(q, t0, side="left")        # faults strictly before this wafer starts
        op_q = np.interp(q, clock_t, clock_h)
        seen = n > 0
        # Operating hours since the last fault of this type. Runs with no earlier one keep the hours since the record began.
        since = op_start.copy()
        since[seen] = op_start[seen] - op_q[n[seen] - 1]
        X[f"history_log_hours_since_{k}"] = np.log1p(np.maximum(since, 0))
        X[f"history_never_{k}"] = (~seen).astype(float)
        # Number of faults in the last 1, 7 and 30 days = faults before this run minus faults before the start of that window.
        # np.log1p(x) is log(1 + x): it compresses large values and also works for 0.
        for days in (1, 7, 30):
            X[f"history_{k}_past_{days}d"] = np.log1p(n - np.searchsorted(q, t0 - days * DAY, side="left"))
        # Past faults per operating hour. The 0.5 and 500 keep the first few rates from being extreme.
        X[f"history_log_rate_{k}"] = np.log((n + 0.5) / (op_start + 500))
        # Is this fault type's last fault more recent than those of the types already checked? Then it becomes the last fault.
        when = np.full(len(w), -np.inf)
        when[seen] = q[n[seen] - 1]
        newer = when > last_time
        last_type[newer], last_time[newer] = k, when[newer]
    for k in FAULTS:
        X[f"history_last_was_{k}"] = (last_type == k).astype(float)

    # wear and workload
    for i, c in enumerate(COUNTERS, 1):
        # Counter value at the end of the previous run. A drop of more than 0.3 (standardized units) counts as a reset.
        before = w[c].shift()
        reset = before.diff() < -0.3
        # Operating hours at the last reset: the start of the run in which the lower value was first seen, carried forward by ffill().
        last_reset = pd.Series(np.where(reset, op_start - np.r_[0, hours[:-1]], np.nan)).ffill().fillna(0).to_numpy()
        X[f"wear_counter{i}"] = before.to_numpy()
        X[f"wear_log_hours_since_reset{i}"] = np.log1p(op_start - last_reset)
    # Seconds between the end of the previous run and the start of this one. The first run has no previous run.
    idle = np.r_[np.nan, np.maximum(t0[1:] - t1[:-1], 0)]
    # Operating hours at the last stop of more than 4 hours, carried forward to the later runs.
    long_stop = pd.Series(np.where(idle > 4 * HOUR, op_start, np.nan)).ffill().fillna(0).to_numpy()
    # A batch is a series of runs with the same runnum. position = 0 for its first run.
    batch = (w["runnum"] != w["runnum"].shift()).cumsum()
    position = w.groupby(batch).cumcount().to_numpy()
    # The first run of a batch, if it is at stage 1, is treated as a conditioning run.
    conditioning = (position == 0) & (w["stage"] == 1).to_numpy()
    X["wear_log_idle_minutes"] = np.log1p(idle / 60)
    X["wear_log_hours_since_long_stop"] = np.log1p(op_start - long_stop)
    X["wear_position_in_batch"] = np.minimum(position, 10).astype(float)
    X["wear_conditioning_wafer"] = conditioning.astype(float)

    # recipe
    h = pd.Series(hours)
    # Usual length of this recipe: median of its last 20 uses. For a new recipe: median of all earlier runs.
    usual = h.groupby(w["recipe"]).transform(lambda q: q.shift().rolling(20, min_periods=1).median())
    X["recipe_log_usual_minutes"] = np.log1p(60 * usual.fillna(h.shift().expanding().median())).to_numpy()
    X["recipe_log_times_used"] = np.log1p(w.groupby("recipe").cumcount()).to_numpy()
    # Calendar time since the tool last started this recipe.
    since = w["t0"] - w.groupby("recipe")["t0"].shift()
    X["recipe_log_hours_since_used"] = np.log1p(since / HOUR).to_numpy()

    # sensors: summarize each finished wafer, then look back
    for group, wanted in SENSOR_GROUPS.items():
        for signal, stats in wanted.items():
            for stat in stats:
                # Score every step against its own past, then find the highest and lowest score within each run.
                z = compare_with_past(s, f"{signal}_{stat}").groupby(s["w"])
                hi, lo = z.max(), z.min()
                # Mean and slope can be unusual in both directions. For scatter, dip and spike only a high value is of interest.
                if stat in ("mean", "slope"):          # keep the sign of the most unusual step
                    v = hi.where(hi.abs() >= lo.abs(), lo)
                else:
                    v = hi
                # One value per run, in run order. Runs with no usable step are blank.
                v = v.reindex(w["w"]).reset_index(drop=True)
                name = f"{group}_{signal}_{stat}"
                # Look back over earlier runs. Each line ends in shift(), so the run being predicted is never included.
                # _last = previous run (or the latest value up to 5 runs further back), _avg5 and _avg20 = averages over 5 and 20 runs,
                # _size5 = average size ignoring the sign, _worst5 = highest of 5 runs, _conditioning = latest conditioning run.
                X[f"{name}_last"] = v.ffill(limit=5).shift().to_numpy()
                X[f"{name}_avg5"] = v.rolling(5, min_periods=1).mean().shift().to_numpy()
                if stat in ("mean", "slope"):
                    X[f"{name}_size5"] = v.abs().rolling(5, min_periods=1).mean().shift().to_numpy()
                    X[f"{name}_avg20"] = v.rolling(20, min_periods=3).mean().shift().to_numpy()
                else:
                    X[f"{name}_worst5"] = v.rolling(5, min_periods=1).max().shift().to_numpy()
                if signal == "pressure" and stat in ("mean", "slope"):
                    X[f"{name}_conditioning"] = v.where(conditioning).ffill().shift().to_numpy()
    return pd.DataFrame(X).astype("float32")


def features_by_tool(wafers, steps, faults, verbose=False):
    """Run build_features on every tool. Returns a dictionary: tool name -> feature table."""
    features = {}
    with warnings.catch_warnings():
        # A blank in the first runs of a tool is expected, so numpy's warnings about it are not shown.
        warnings.simplefilter("ignore", RuntimeWarning)
        for tool in wafers:
            features[tool] = build_features(wafers[tool], steps[tool], faults[tool])
            if verbose:
                print(tool, end=" ")
    if verbose:
        print()
    return features


def make_labels(tool, w, f, horizon_hours=None):
    """First fault after each run starts (before the next run, or within horizon_hours) and the part of the record it is in."""
    t0 = w["t0"].to_numpy(float)
    record_end = float(w["t1"].iloc[-1])
    # Each run is judged on one window of time. It opens when the run starts, and closes when the next run starts
    # or after horizon_hours. The last run has no next run, so its window never closes.
    end = np.r_[t0[1:], np.inf] if horizon_hours is None else t0 + horizon_hours * HOUR
    q = f["time"].to_numpy(float)
    # j = position of the first fault at or after each run start. The extra infinity and 0 at the end stand for "no later fault".
    j = np.searchsorted(q, t0, side="left")
    when = np.r_[q, np.inf][j]
    kind = np.r_[f["fault"].map(CLASSES.index).to_numpy(), 0][j]
    # The run counts as a fault run if that first fault comes before the window closes.
    hit = when < end
    before = np.r_[-np.inf, q][j]                      # most recent fault of any type
    # Split the tool's record by time at 60% and 75%, so a model is always tested on the future.
    # A run belongs to a period only if its whole window is inside it. Runs whose window crosses a limit are dropped.
    first, span = t0[0], record_end - t0[0]
    c60, c75 = first + 0.60 * span, first + 0.75 * span
    part = np.select([end <= c60, (t0 >= c60) & (end <= c75), (t0 >= c75) & (end <= record_end)],
                     ["training", "validation", "final test"], "dropped")
    # One row per run. y = 0 none, 1 low, 2 high, 3 leak. event names the fault behind y, so that a fault seen by several
    # runs can be counted once. quiet = True marks runs where a fault would be "out of the blue".
    return pd.DataFrame({"tool": tool, "t0": t0, "y": np.where(hit, kind, 0), "part": part,
                         "event": np.where(hit, [f"{tool}_{x:.0f}" for x in when], ""),
                         "quiet": t0 - before > DAY})   # no fault of any type in the past 24 hours


def runs_since(w, f, fault):
    """Runs since the last fault of this type, for each run of one tool. 0 = first run after the fault."""
    t0 = w["t0"].to_numpy(float)
    q = f.loc[f["fault"] == fault, "time"].to_numpy(float)
    n = np.searchsorted(q, t0, side="left")                 # faults strictly before this run starts
    since = np.arange(len(t0), dtype=float)                 # none yet: runs since the record began
    seen = n > 0
    # Run number minus the number of the first run that started after the fault.
    since[seen] -= np.searchsorted(t0, q[n[seen] - 1], side="left")
    return since


def add_runs_since(X, wafers, faults, which=FAULTS):
    """Add the log of the runs since each fault type to the feature table X."""
    for fault in which:
        # Tools are put one after the other in the same order as in X.
        X[f"history_log_runs_since_{fault}"] = np.log1p(np.concatenate([runs_since(wafers[t], faults[t], fault) for t in wafers])).astype("float32")


def recent_leak(w, f):
    """True for runs that start within 24 hours after a leak."""
    t0, q = w["t0"].to_numpy(float), f.loc[f["fault"] == "leak", "time"].to_numpy(float)
    return t0 - np.r_[-np.inf, q][np.searchsorted(q, t0, side="left")] <= DAY


def load_data(tools=TOOLS):
    """Everything the model notebooks start from: run summaries, faults, labels (info) and the 90 features (X), one row per run."""
    # info and X have the same rows in the same order: tool by tool, and by time within each tool.
    wafers, steps = load_runs(tools)
    faults = load_faults(tools)
    features = features_by_tool(wafers, steps, faults)
    info = pd.concat([make_labels(t, wafers[t], faults[t]) for t in tools], ignore_index=True)
    X = pd.concat([features[t] for t in tools], ignore_index=True)
    assert len(X) == len(info)
    return wafers, faults, info, X


def split(info):
    """Which runs are training, validation and final test."""
    # Three arrays of True and False, one value per run. Dropped runs are False in all three.
    part = info["part"].to_numpy()
    return part == "training", part == "validation", part == "final test"
