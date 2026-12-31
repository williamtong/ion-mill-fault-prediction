"""Names, colors and column lists shared by the notebooks."""
from pathlib import Path

# Folders. ROOT is the code/ folder, wherever the project is saved.
ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "train"
# Tool names are the first 6 characters of the file names, such as 01_M01.
TOOLS = sorted(p.name[:6] for p in TRAIN.glob("*_DC_train.csv"))

# The label of a run is a number: its position in CLASSES. FAULTS leaves out "none", so the fault numbers start at 1
# and loops over the faults use enumerate(FAULTS, 1).
CLASSES = ["none", "low", "high", "leak"]      # coded 0, 1, 2, 3
FAULTS = CLASSES[1:]
# Fault names in the logs and the short names used everywhere else. Two spellings of "high" are the same fault.
SHORT = {"FlowCool Pressure Dropped Below Limit": "low",
         "Flowcool Pressure Too High Check Flowcool Pump": "high",
         "Flowcool Pressure Too High Check Flowcool Pump [NoWaferID]": "high",
         "Flowcool leak": "leak"}
# Seconds in an hour and in a day. All times in the data are in seconds.
HOUR, DAY = 3600, 86400

# Raw columns the features are made from. Counters add up the use of a part and drop back when it is probably replaced.
COUNTERS = ["ETCHSOURCEUSAGE", "ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER"]
# Sensor columns and the short names used in the feature names.
SIGNALS = {"FLOWCOOLPRESSURE": "pressure", "FLOWCOOLFLOWRATE": "flow", "ETCHBEAMCURRENT": "beam",
           "ETCHSUPPRESSORCURRENT": "suppressor", "IONGAUGEPRESSURE": "chamber"}
# What is measured for each sensor in each recipe step. The formulas are in summarize() in featurize.py:
# mean = average level, slope = trend, scatter = standard deviation around the trend line,
# dip and spike = largest distance below and above the trend line.
STATS = ["mean", "slope", "scatter", "dip", "spike"]
GROUPS = ["history", "wear", "recipe", "pressure", "plasma"]          # feature groups, the first word of each feature name
# Which measurements are used as features: all five for helium pressure, only the mean for helium flow,
# and mean, slope and scatter for the beam, the suppressor and the chamber.
SENSOR_GROUPS = {"pressure": {"pressure": STATS, "flow": ["mean"]},
                 "plasma": {s: ["mean", "slope", "scatter"] for s in ("beam", "suppressor", "chamber")}}

# Plot colors, line styles and matplotlib settings, so the same fault looks the same in every figure.
COLOR = {"low": "#0072B2", "high": "purple", "leak": "red"}           # model notebooks
EXPLORE_COLOR = {"low": "#0072B2", "high": "#D55E00", "leak": "red"}  # notebooks 01 and 01b
STYLE = {"low": "-", "high": "--", "leak": ":"}
PLOT_STYLE = {"figure.dpi": 110, "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
              "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
