# Predicting Failures in Ion Mill Tools

**Can a tool's own history and sensor readings warn us before it fails?** This project uses about 15 months of data from each of 20 ion mills to rate the risk of three cooling failures before every run, and to explain each rating.

## Key results

All results are on the newest 25% of each tool's record, which the models did not learn from: 78,954 runs, 208 of them followed by a failure.

- **Nearly half of the failures came from a small, identifiable group of runs.** The 5% of runs that our GBM model (explained below) rated riskiest included **101 of the 208 failures**. Picking 5% of runs at random would find about 10.
- **The models do much better than knowing which tools fail most.** With 5% of runs flagged for each failure type, the GBM caught **116 of 208** failures. A simple rule that flags the tools with the highest past failure rates caught about 34.
- **A much simpler model ranks runs almost as well.** Logistic regression with only 16 to 34 features ranked runs about as well as the same model with all 93.
- **Every prediction can be explained.** Shapley analysis shows which readings raised or lowered the risk for a single run, so an engineer has a place to start looking.
- **Recent failure history is the strongest warning sign for lows and highs. For leaks, sensor readings matter more,** led by low helium pressure in the last run.

**Why this matters:** maintenance time is limited, and most runs end normally. A ranked list of the riskiest runs, each with its reasons, can help engineers decide which tool to check first. It is a guide for attention, not an automatic stop: most flagged runs were still not followed by a failure ([Limits](#limits-of-the-results)).

## Background

![An ion mill etching system](images/ion-mill.webp)

*An ion mill etching system. Image: PHM Society, [2018 Data Challenge](https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2018-b/phm-data-challenge-6/).*

An ion mill removes material from a wafer by hitting it with a beam of ions in a vacuum chamber. It works like sandblasting at the atomic scale. The wafer sits on a fixture that tilts and rotates, so the beam strikes at the chosen angle and etches evenly.

The beam also heats the wafer, and in a vacuum there is almost no air to carry that heat away. The tool solves this with a cooling system called **flowcool**: helium flows behind the wafer and carries heat to a water cooled fixture. An O-ring keeps the helium out of the vacuum chamber.

This project covers three failures of that cooling system:

| Failure | Message in the fault log | What it means |
|---|---|---|
| **Low** | FlowCool Pressure Dropped Below Limit | Too little helium pressure behind the wafer, so it may not be cooled properly |
| **High** | Flowcool Pressure Too High Check Flowcool Pump | Helium pressure is building up; the message points to the pump that removes it |
| **Leak** | Flowcool leak | Helium is escaping from the cooling system, for example past the O-ring into the chamber |

The data comes from the [PHM Society 2018 Data Challenge](https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2018-b/phm-data-challenge-6/), whose chairs were from Seagate Technology. The training set has 20 tools, with readings about every 4 seconds of pressures, gas flows, beam settings, wafer position and part usage. It logs 1,211 unique failures: 741 low, 333 high and 137 leak.

Two things make the problem hard. The data is anonymized, with no physical units. Also, each failure is logged when an operator shut the tool down, and the real problem may have started much earlier.

## Goals

**1. Predict the next failure, and explain each prediction.** Before each run (one recipe on one wafer), the models give a risk score for a low, high or leak failure before the next run starts. Shapley analysis then shows which readings raised or lowered the risk in that particular case. Together, these can help engineers decide which tool needs preventive maintenance (PM), and where to look first.

**2. Find the key contributors to failures overall.** Looking across all tools and runs shows which factors are most strongly linked to each type of failure. This can guide the wider maintenance plan: what to monitor, inspect or service more closely.

## Data

### What was recorded

| | |
|---|---|
| Tools | 20 ion mills, named `01_M01` to `10_M02` |
| Time covered | About 15 months per tool (median 449 days) |
| Sensor readings | 82 million rows, about one every 4 seconds while a tool is recording |
| Runs | About 328,000. A **run** is one recipe on one wafer, typically about 12 minutes |
| Failures | 1,211 unique: 741 low, 333 high, 137 leak |

Each tool has one file of sensor readings and one log of failure times. The data also includes the time remaining until the next failure for each reading.

### Original features, as supplied

These are the 24 original features, exactly as the competition supplied them. The organizers had already anonymized the values, but nothing here has been changed for this project.

**What it is** comes from the competition's definitions and the data itself. **What it tells an engineer** is general ion mill knowledge, not something the competition states.

| Column                         | Plain name                    | What it is                                                             | What it tells an engineer                                                                                                                                        |
|:-------------------------------|:------------------------------|:-----------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Wafer and recipe**           |                               |                                                                        |                                                                                                                                                                  |
| `time`                         | Time                          | Seconds from an arbitrary start                                        | The order of events and gaps in the record, but not the calendar date                                                                                            |
| `Tool`                         | Tool ID                       | Which ion mill                                                         | Tools fail at very different rates, so compare each tool with itself                                                                                             |
| `Lot`                          | Wafer ID                      | Which wafer                                                            | Despite the name, it identifies a wafer and not a lot                                                                                                            |
| `stage`                        | Processing stage              | Where the wafer is in its processing sequence                          | The same tool etches wafers at different stages                                                                                                                  |
| `runnum`                       | Run number                    | Described as the number of times the tool has been run                 | In the data, several wafers share one number (typically 4), so it acts as a batch number                                                                         |
| `recipe`                       | Recipe                        | The set of tool settings used                                          | Normal readings depend on the recipe                                                                                                                             |
| `recipe_step`                  | Recipe step                   | The step within the recipe                                             | Compare readings only within the same recipe and step                                                                                                            |
| `ACTUALSTEPDURATION`           | Step time                     | Measured length of the step                                            | An unusually long step can mean the tool waited or was interrupted                                                                                               |
| **Wafer cooling (flowcool)**   |                               |                                                                        |                                                                                                                                                                  |
| `FLOWCOOLFLOWRATE`             | Helium flow                   | Helium flow through the cooling circuit, set by a mass flow controller | How much helium is supplied. It is controlled, so it should stay near its setting                                                                                |
| `FLOWCOOLPRESSURE`             | Helium pressure               | The pressure that results from that flow                               | The most direct view of cooling health. At the same flow, falling pressure suggests helium is escaping, and rising pressure suggests it is not being pumped away |
| **Ion beam**                   |                               |                                                                        |                                                                                                                                                                  |
| `ETCHBEAMVOLTAGE`              | Beam voltage                  | Voltage on the beam grid, the first plate the ions pass through        | Sets the energy of each ion                                                                                                                                      |
| `ETCHBEAMCURRENT`              | Beam current                  | Ion current, which sets how many ions travel to the wafer              | Closely tied to how fast the wafer etches                                                                                                                        |
| `ETCHSUPPRESSORVOLTAGE`        | Suppressor voltage            | Voltage on the suppressor grid, the second plate                       | Helps pull ions out and stops electrons flowing back into the source                                                                                             |
| `ETCHSUPPRESSORCURRENT`        | Suppressor current            | Ions that hit the suppressor grid instead of passing through           | Should be small. A rise can point to grid wear, misalignment or deposits                                                                                         |
| `ETCHGASCHANNEL1READBACK`      | Argon flow to the source      | Argon supplied to the ion source                                       | The gas that becomes the ion beam. Instability here can upset the beam                                                                                           |
| `ETCHPBNGASREADBACK`           | Argon flow to the neutralizer | Argon supplied to the PBN, the beam neutralizer                        | The neutralizer adds electrons so the positive beam does not charge the wafer                                                                                    |
| **Vacuum chamber**             |                               |                                                                        |                                                                                                                                                                  |
| `IONGAUGEPRESSURE`             | Chamber pressure              | Pressure in the main process chamber under vacuum                      | A rise can mean a leak, outgassing or weak pumping. A small helium leak may be too small to see here                                                             |
| **Wafer position and shutter** |                               |                                                                        |                                                                                                                                                                  |
| `FIXTURETILTANGLE`             | Tilt angle                    | The angle set between wafer and beam                                   | Affects etch rate and the shape of etched features                                                                                                               |
| `ROTATIONSPEED`                | Rotation speed                | The rotation speed set for the wafer                                   | Rotation evens out the etch across the wafer                                                                                                                     |
| `ACTUALROTATIONANGLE`          | Rotation angle                | Measured rotation position                                             | Shows what the fixture did, not only what was asked                                                                                                              |
| `FIXTURESHUTTERPOSITION`       | Shutter position              | Whether the shutter shields the wafer from the beam                    | Shows when etching can start. Coded 0, 1, 2, 3 or 255 with no key; 0 is probably closed and 1 open                                                               |
| **Part usage**                 |                               |                                                                        |                                                                                                                                                                  |
| `ETCHSOURCEUSAGE`              | Grid usage                    | Usage counter for the grid assembly                                    | Age of the grids                                                                                                                                                 |
| `ETCHAUXSOURCETIMER`           | Shield usage 1                | Usage counter for the chamber shields                                  | Age of the shields, which catch etched material                                                                                                                  |
| `ETCHAUX2SOURCETIMER`          | Shield usage 2                | Second usage counter for the chamber shields                           | Age of the shields, as above                                                                                                                                     |

The usage counters climb steadily and sometimes drop back sharply. A drop probably means the part was replaced or cleaned, which makes these counters the closest thing to a maintenance record in the data.

### Feature engineering: from sensor readings to model inputs

The models do not see these readings directly. They use 93 features engineered from them, using only what was known before each run started:

| Group                    | Features | What it captures                                                                      |
|:-------------------------|:---------|:--------------------------------------------------------------------------------------|
| Failure history          | 24       | Past failures on this tool                                                            |
| Wear and workload        | 10       | Part age, idle time and place in the batch                                            |
| Recipe                   | 3        | The recipe about to run                                                               |
| Helium pressure and flow | 23       | How the cooling behaved on earlier runs                                               |
| Beam and chamber         | 33       | How the beam current, suppressor current and chamber pressure behaved on earlier runs |

**How the sensor features are engineered**

The 56 helium, beam and chamber features are built in three steps.

**1. Summarize each recipe step.** Only steady readings count: helium must be on, and the first 60 seconds and last 8 seconds of the step are left out. A straight line is fitted to what remains.

| Measure                                       | What it is                                                                                           | What it could show                                                      |
|:----------------------------------------------|:-----------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------|
| **Average**                                   | The average reading during the step                                                                  | The level has shifted, such as helium pressure sitting lower than usual |
| **Linear fit slope**                          | The slope of that straight line: how fast the reading rises or falls during the step                 | A drift, such as pressure slowly falling while helium flows             |
| **Scatter (std dev from linear fitted line)** | The standard deviation of the readings around that line, so a steady drift does not count as scatter | An unsteady reading                                                     |
| **Dip**                                       | The largest drop below the trend                                                                     | A brief loss of pressure                                                |
| **Spike**                                     | The largest rise above the trend                                                                     | A brief surge in pressure                                               |

**2. Compare with normal.** Each result is compared with the previous 50 times the same tool ran the same recipe step. A value of 0 is normal, and -3 is well below normal. If a run has several steps, the most unusual one is kept.

**3. Look back over earlier runs.** One run can be a fluke, so the features cover different periods:

| Look back                             | What it is                                                                                | What it could show                          |
|:--------------------------------------|:------------------------------------------------------------------------------------------|:--------------------------------------------|
| **Last run**                          | The run just before this one                                                              | A sudden change                             |
| **Average of the last 5 runs**        | Highs and lows can cancel out                                                             | A change that persists                      |
| **Average of the last 20 runs**       | As above, over a longer period                                                            | A slow drift                                |
| **Average size over the last 5 runs** | How far from normal, ignoring direction                                                   | Readings that swing both ways               |
| **Worst of the last 5 runs**          | The largest single value                                                                  | One bad run among normal ones               |
| **Last conditioning run**             | The most recent run that looks like a conditioning wafer (first in its batch, at stage 1) | A change under similar conditions each time |

Average and linear fit slope use every look back except "worst". Scatter, dip and spike use the last run, the average of 5 and the worst of 5. The conditioning run is used only for helium pressure.

### The 93 features actually used in models

These are all the inputs, before any feature selection or PCA (principal component analysis, which combines them into fewer variables). Names with `log` are on a log scale, and so are the counts of past failures. Helium, beam and chamber features are measured against normal, so 0 is normal.

| Feature number | Feature                                | Group             | Meaning and how engineered                                                                  |
|:---------------|:---------------------------------------|:------------------|:--------------------------------------------------------------------------------------------|
| 1              | `history_log_hours_since_low`          | Failure history   | Operating hours since the last low                                                          |
| 2              | `history_never_low`                    | Failure history   | 1 if the tool has not had a low yet, otherwise 0                                            |
| 3              | `history_low_past_1d`                  | Failure history   | Number of lows in the past day                                                              |
| 4              | `history_low_past_7d`                  | Failure history   | Number of lows in the past 7 days                                                           |
| 5              | `history_low_past_30d`                 | Failure history   | Number of lows in the past 30 days                                                          |
| 6              | `history_log_rate_low`                 | Failure history   | Lows per operating hour so far                                                              |
| 7              | `history_log_hours_since_high`         | Failure history   | Operating hours since the last high                                                         |
| 8              | `history_never_high`                   | Failure history   | 1 if the tool has not had a high yet, otherwise 0                                           |
| 9              | `history_high_past_1d`                 | Failure history   | Number of highs in the past day                                                             |
| 10             | `history_high_past_7d`                 | Failure history   | Number of highs in the past 7 days                                                          |
| 11             | `history_high_past_30d`                | Failure history   | Number of highs in the past 30 days                                                         |
| 12             | `history_log_rate_high`                | Failure history   | Highs per operating hour so far                                                             |
| 13             | `history_log_hours_since_leak`         | Failure history   | Operating hours since the last leak                                                         |
| 14             | `history_never_leak`                   | Failure history   | 1 if the tool has not had a leak yet, otherwise 0                                           |
| 15             | `history_leak_past_1d`                 | Failure history   | Number of leaks in the past day                                                             |
| 16             | `history_leak_past_7d`                 | Failure history   | Number of leaks in the past 7 days                                                          |
| 17             | `history_leak_past_30d`                | Failure history   | Number of leaks in the past 30 days                                                         |
| 18             | `history_log_rate_leak`                | Failure history   | Leaks per operating hour so far                                                             |
| 19             | `history_log_runs_since_low`           | Failure history   | Runs since the last low                                                                     |
| 20             | `history_log_runs_since_high`          | Failure history   | Runs since the last high                                                                    |
| 21             | `history_log_runs_since_leak`          | Failure history   | Runs since the last leak                                                                    |
| 22             | `history_last_was_low`                 | Failure history   | 1 if the most recent failure was a low, otherwise 0                                         |
| 23             | `history_last_was_high`                | Failure history   | 1 if the most recent failure was a high, otherwise 0                                        |
| 24             | `history_last_was_leak`                | Failure history   | 1 if the most recent failure was a leak, otherwise 0                                        |
| 25             | `wear_counter1`                        | Wear and workload | Usage counter for the grids                                                                 |
| 26             | `wear_log_hours_since_reset1`          | Wear and workload | Operating hours since the grid counter dropped back, probably a part change                 |
| 27             | `wear_counter2`                        | Wear and workload | Usage counter for the first shield                                                          |
| 28             | `wear_log_hours_since_reset2`          | Wear and workload | Operating hours since the first shield counter dropped back, probably a part change         |
| 29             | `wear_counter3`                        | Wear and workload | Usage counter for the second shield                                                         |
| 30             | `wear_log_hours_since_reset3`          | Wear and workload | Operating hours since the second shield counter dropped back, probably a part change        |
| 31             | `wear_log_idle_minutes`                | Wear and workload | Idle minutes before this run                                                                |
| 32             | `wear_log_hours_since_long_stop`       | Wear and workload | Operating hours since the tool last sat idle for over 4 hours                               |
| 33             | `wear_position_in_batch`               | Wear and workload | Position in the batch (0 is first)                                                          |
| 34             | `wear_conditioning_wafer`              | Wear and workload | 1 if this looks like a conditioning run, otherwise 0                                        |
| 35             | `recipe_log_usual_minutes`             | Recipe            | Usual length of the recipe about to run, in minutes                                         |
| 36             | `recipe_log_times_used`                | Recipe            | Times this tool has already run this recipe                                                 |
| 37             | `recipe_log_hours_since_used`          | Recipe            | Hours since this tool last started this recipe                                              |
| 38             | `pressure_pressure_mean_last`          | Helium            | Helium pressure, average: last run                                                          |
| 39             | `pressure_pressure_mean_avg5`          | Helium            | Helium pressure, average: average of the last 5 runs                                        |
| 40             | `pressure_pressure_mean_size5`         | Helium            | Helium pressure, average: average size over the last 5 runs, ignoring direction             |
| 41             | `pressure_pressure_mean_avg20`         | Helium            | Helium pressure, average: average of the last 20 runs                                       |
| 42             | `pressure_pressure_mean_conditioning`  | Helium            | Helium pressure, average: last conditioning run                                             |
| 43             | `pressure_pressure_slope_last`         | Helium            | Helium pressure, linear fit slope: last run                                                 |
| 44             | `pressure_pressure_slope_avg5`         | Helium            | Helium pressure, linear fit slope: average of the last 5 runs                               |
| 45             | `pressure_pressure_slope_size5`        | Helium            | Helium pressure, linear fit slope: average size over the last 5 runs, ignoring direction    |
| 46             | `pressure_pressure_slope_avg20`        | Helium            | Helium pressure, linear fit slope: average of the last 20 runs                              |
| 47             | `pressure_pressure_slope_conditioning` | Helium            | Helium pressure, linear fit slope: last conditioning run                                    |
| 48             | `pressure_pressure_scatter_last`       | Helium            | Helium pressure, scatter (std dev from linear fitted line): last run                        |
| 49             | `pressure_pressure_scatter_avg5`       | Helium            | Helium pressure, scatter (std dev from linear fitted line): average of the last 5 runs      |
| 50             | `pressure_pressure_scatter_worst5`     | Helium            | Helium pressure, scatter (std dev from linear fitted line): worst of the last 5 runs        |
| 51             | `pressure_pressure_dip_last`           | Helium            | Helium pressure, largest dip: last run                                                      |
| 52             | `pressure_pressure_dip_avg5`           | Helium            | Helium pressure, largest dip: average of the last 5 runs                                    |
| 53             | `pressure_pressure_dip_worst5`         | Helium            | Helium pressure, largest dip: worst of the last 5 runs                                      |
| 54             | `pressure_pressure_spike_last`         | Helium            | Helium pressure, largest spike: last run                                                    |
| 55             | `pressure_pressure_spike_avg5`         | Helium            | Helium pressure, largest spike: average of the last 5 runs                                  |
| 56             | `pressure_pressure_spike_worst5`       | Helium            | Helium pressure, largest spike: worst of the last 5 runs                                    |
| 57             | `pressure_flow_mean_last`              | Helium            | Helium flow, average: last run                                                              |
| 58             | `pressure_flow_mean_avg5`              | Helium            | Helium flow, average: average of the last 5 runs                                            |
| 59             | `pressure_flow_mean_size5`             | Helium            | Helium flow, average: average size over the last 5 runs, ignoring direction                 |
| 60             | `pressure_flow_mean_avg20`             | Helium            | Helium flow, average: average of the last 20 runs                                           |
| 61             | `plasma_beam_mean_last`                | Beam and chamber  | Beam current, average: last run                                                             |
| 62             | `plasma_beam_mean_avg5`                | Beam and chamber  | Beam current, average: average of the last 5 runs                                           |
| 63             | `plasma_beam_mean_size5`               | Beam and chamber  | Beam current, average: average size over the last 5 runs, ignoring direction                |
| 64             | `plasma_beam_mean_avg20`               | Beam and chamber  | Beam current, average: average of the last 20 runs                                          |
| 65             | `plasma_beam_slope_last`               | Beam and chamber  | Beam current, linear fit slope: last run                                                    |
| 66             | `plasma_beam_slope_avg5`               | Beam and chamber  | Beam current, linear fit slope: average of the last 5 runs                                  |
| 67             | `plasma_beam_slope_size5`              | Beam and chamber  | Beam current, linear fit slope: average size over the last 5 runs, ignoring direction       |
| 68             | `plasma_beam_slope_avg20`              | Beam and chamber  | Beam current, linear fit slope: average of the last 20 runs                                 |
| 69             | `plasma_beam_scatter_last`             | Beam and chamber  | Beam current, scatter (std dev from linear fitted line): last run                           |
| 70             | `plasma_beam_scatter_avg5`             | Beam and chamber  | Beam current, scatter (std dev from linear fitted line): average of the last 5 runs         |
| 71             | `plasma_beam_scatter_worst5`           | Beam and chamber  | Beam current, scatter (std dev from linear fitted line): worst of the last 5 runs           |
| 72             | `plasma_suppressor_mean_last`          | Beam and chamber  | Suppressor current, average: last run                                                       |
| 73             | `plasma_suppressor_mean_avg5`          | Beam and chamber  | Suppressor current, average: average of the last 5 runs                                     |
| 74             | `plasma_suppressor_mean_size5`         | Beam and chamber  | Suppressor current, average: average size over the last 5 runs, ignoring direction          |
| 75             | `plasma_suppressor_mean_avg20`         | Beam and chamber  | Suppressor current, average: average of the last 20 runs                                    |
| 76             | `plasma_suppressor_slope_last`         | Beam and chamber  | Suppressor current, linear fit slope: last run                                              |
| 77             | `plasma_suppressor_slope_avg5`         | Beam and chamber  | Suppressor current, linear fit slope: average of the last 5 runs                            |
| 78             | `plasma_suppressor_slope_size5`        | Beam and chamber  | Suppressor current, linear fit slope: average size over the last 5 runs, ignoring direction |
| 79             | `plasma_suppressor_slope_avg20`        | Beam and chamber  | Suppressor current, linear fit slope: average of the last 20 runs                           |
| 80             | `plasma_suppressor_scatter_last`       | Beam and chamber  | Suppressor current, scatter (std dev from linear fitted line): last run                     |
| 81             | `plasma_suppressor_scatter_avg5`       | Beam and chamber  | Suppressor current, scatter (std dev from linear fitted line): average of the last 5 runs   |
| 82             | `plasma_suppressor_scatter_worst5`     | Beam and chamber  | Suppressor current, scatter (std dev from linear fitted line): worst of the last 5 runs     |
| 83             | `plasma_chamber_mean_last`             | Beam and chamber  | Chamber pressure, average: last run                                                         |
| 84             | `plasma_chamber_mean_avg5`             | Beam and chamber  | Chamber pressure, average: average of the last 5 runs                                       |
| 85             | `plasma_chamber_mean_size5`            | Beam and chamber  | Chamber pressure, average: average size over the last 5 runs, ignoring direction            |
| 86             | `plasma_chamber_mean_avg20`            | Beam and chamber  | Chamber pressure, average: average of the last 20 runs                                      |
| 87             | `plasma_chamber_slope_last`            | Beam and chamber  | Chamber pressure, linear fit slope: last run                                                |
| 88             | `plasma_chamber_slope_avg5`            | Beam and chamber  | Chamber pressure, linear fit slope: average of the last 5 runs                              |
| 89             | `plasma_chamber_slope_size5`           | Beam and chamber  | Chamber pressure, linear fit slope: average size over the last 5 runs, ignoring direction   |
| 90             | `plasma_chamber_slope_avg20`           | Beam and chamber  | Chamber pressure, linear fit slope: average of the last 20 runs                             |
| 91             | `plasma_chamber_scatter_last`          | Beam and chamber  | Chamber pressure, scatter (std dev from linear fitted line): last run                       |
| 92             | `plasma_chamber_scatter_avg5`          | Beam and chamber  | Chamber pressure, scatter (std dev from linear fitted line): average of the last 5 runs     |
| 93             | `plasma_chamber_scatter_worst5`        | Beam and chamber  | Chamber pressure, scatter (std dev from linear fitted line): worst of the last 5 runs       |

### Limits of the data

- **No physical units.** Values were anonymized and appear to be rescaled so that most sit near 0. They show whether a reading is higher or lower than usual, not its actual pressure, flow or voltage.
- **No maintenance records.** The data shows when a tool failed, but not what was found or fixed.
- **The failure time is when the tool was stopped,** not when the problem began. Only 424 of the 1,211 failures were logged during a run. The others came between runs, sometimes many hours after the last reading.
- **Some useful readings are missing,** including wafer temperature, cooling water, pump condition and RF power.

## Approach: a hazard model

**The basic idea:** before each run, use the data from earlier runs to predict whether a failure will come before the next run starts. Then move forward one run and do it again.

### What a hazard is

A **hazard** is nominally the probability that a tool fails before its next run starts, given everything known right now.

We cannot calculate the hazard reliably, because there are too few failures, especially highs and leaks, to calibrate the models. Instead, the models give a **risk score**, which is an uncalibrated probability: the higher the score, the higher the risk. It is best used to rank runs from lower to higher risk, not read as an exact percentage.

If you work in manufacturing, you may already know the idea. MTBF (mean time between failures) gives one average for a tool's whole life. The bathtub curve goes further: it shows that the risk is not constant, but high for new parts, low in mid life and high again as parts wear out. That curve is a hazard curve. A hazard model goes one step further still and estimates the risk **for this tool, right now**, from its own recent history and sensor readings.

The training data shows why this matters. On average, 1 run in about 490 was followed by a low. But the risk depends heavily on how recently the tool had one:

| Runs since the last low | Runs        | Followed by a low | Hazard: chance per run |
|:------------------------|:------------|:------------------|:-----------------------|
| 1 to 10                 | 3,781       | 70                | 1.85%                  |
| 11 to 100               | 20,249      | 196               | 0.97%                  |
| 101 to 1,000            | 47,043      | 113               | 0.24%                  |
| More than 1,000         | 55,443      | 20                | 0.04%                  |
| No low yet              | 76,591      | 16                | 0.02%                  |
| **All runs**            | **203,107** | **415**           | **0.20%**              |

An average would treat all these runs alike. In fact, a low was about 50 times more likely in the first 10 runs after a low than after more than 1,000 runs without one. Part of that gap is because some tools fail more often than others.

Small risks also add up. A risk of 0.2% per run sounds tiny, but if it stayed there for 100 runs, it would become about an 18% chance of at least one failure.

### Why we picked it

| What the tools are like                       | How a hazard model handles it                                                  |
|:----------------------------------------------|:-------------------------------------------------------------------------------|
| Failures are rare, and most runs end normally | Every run is evidence, including those with no failure                         |
| The record ends while tools are still running | Runs with no failure yet still count. Nothing has to be thrown away or guessed |
| The same tool fails again and again           | The risk is worked out for every run, before and after each failure            |
| Conditions change from run to run             | The risk is updated each time, using the latest readings                       |
| A tool can fail in three different ways       | Low, high and leak each get their own risk score                               |

The main alternative is to predict the time left until the next failure, which is what the competition asked for. That works best when parts wear out steadily. Here, many failures give little warning in the sensor readings, so "how risky is the next run?" is a more realistic question, and one an engineer can act on.

### How we apply it

1. **Make one row for each run.** The model looks at the tool just before the run starts.
2. **Describe the tool at that moment** with the 93 features above, using only what was already known.
3. **Record what happened next:** a low, a high, a leak or no failure before the next run started.
4. **Train the model** to link the features to what happened next.
5. **Predict.** For a new run, the model gives three risk scores: one each for a low, a high and a leak before the next run starts.

The training table looks like this (made-up values, to show the layout):

| Run | Runs since the last low | Helium pressure, last run | ... 91 more features | What happened next |
|:----|:------------------------|:--------------------------|:---------------------|:-------------------|
| 1   | 250                     | Normal                    | ...                  | No failure         |
| 2   | 251                     | A little low              | ...                  | No failure         |
| 3   | 252                     | Well below normal         | ...                  | **Low**            |
| 4   | 1                       | Normal                    | ...                  | No failure         |

Statisticians call this a **discrete time hazard model with competing risks**. "Discrete time" means that time moves in steps, here one run at a time. "Competing risks" means that more than one kind of failure can come next.

### How the model looks back

This is the heart of the method. The model never sees sensor readings from the run it is predicting. It only knows what came before, plus what is known at the start, such as which recipe is about to run.

**Step 1. Boil each finished run down to a few numbers.** A run has a reading about every 4 seconds, which is far too much detail. So for each sensor we keep a few measures, mainly these three:

| Measure                   | Question it answers                               |
|:--------------------------|:--------------------------------------------------|
| **Average**               | Was the level higher or lower than usual?         |
| **Slope** (change)        | Was the reading rising or falling during the run? |
| **Scatter** (fluctuation) | Was the reading steady or jumping around?         |

Helium pressure also gets its largest dip and largest spike. Every measure is then compared with the previous 50 times the same tool ran the same recipe step. That comparison sets what "normal" means: 0 is normal, and a minus sign means below normal.

**Step 2. Look back over the last 1, 5 and 20 runs.** One run can mislead, so the model gets views of different lengths:

| How far back     | What it is good at                                                          |
|:-----------------|:----------------------------------------------------------------------------|
| **Last run**     | Catching a sudden change                                                    |
| **Last 5 runs**  | Catching a change that persists. One odd run has less effect                |
| **Last 20 runs** | Catching a slow drift. This is the steadiest view, but the slowest to react |

**Step 3. Slide the window forward.** When a run finishes, it enters the window, the oldest run drops out, and everything is calculated again for the next prediction.

![To predict run 21 the model looks back at runs 1 to 20. For run 22 the window moves to runs 2 to 21, for run 23 to runs 3 to 22, and for run 24 to runs 4 to 23](images/sliding-window.svg)

**How the model looks back.** Each box is one run, whatever its length. To predict run 21, the model uses runs 1 to 20. For each later run, the window moves forward by one run.

Here is the 5 run window at work, using made-up helium pressure values:

| Run being predicted | Runs in the window | Their helium pressure averages | Last run | Average of the last 5 runs |
|:--------------------|:-------------------|:-------------------------------|:---------|:---------------------------|
| 21                  | 16 to 20           | 0.0, -0.5, -1.0, -1.5, -2.0    | -2.0     | **-1.0**                   |
| 22                  | 17 to 21           | -0.5, -1.0, -1.5, -2.0, -3.0   | -3.0     | **-1.6**                   |
| 23                  | 18 to 22           | -1.0, -1.5, -2.0, -3.0, -2.5   | -2.5     | **-2.0**                   |
| 24                  | 19 to 23           | -1.5, -2.0, -3.0, -2.5, -3.5   | -3.5     | **-2.5**                   |

The average falls from -1.0 to -2.5 as the older, normal runs drop out and the newer, lower ones come in. That is how the model notices pressure slipping over several runs.

Each tool has its own window, so runs from different tools are never mixed. Past failures are tracked in a similar way, but by time: the model counts the lows, highs and leaks in the past 1, 7 and 30 days, and how long ago each last happened.

### How the data is divided

![Each tool's record is divided by time: the oldest 60% for training, the next 15% for validation and the newest 25% for testing](images/data-split.svg)

**How the data is split.** Each tool's record is cut by time into training (oldest 60%), validation (next 15%) and final test (newest 25%). "Failures" here means runs followed by a failure. If several failures came before the next run, only the first is counted, so the total is lower than the 1,211 logged.

| Part | Share | What it is for |
|:-----------|:-----------|:------------------------------------------------------------------------|
| Train      | Oldest 60% | The model learns the patterns                                           |
| Validation | Next 15%   | We compare settings and choose the best, as in a trial run              |
| Test       | Newest 25% | Held back until the settings are chosen, then used to score the model   |

Each of the 20 tools is divided this way along its own timeline. The data is **not shuffled**, because shuffling would let the model learn from the future to predict the past, and its scores would look better than they would be in a real fab.

Before the final scoring, the model is trained again on the train and validation data together, so it learns from as much of the past as possible.

## Modeling: four steps

We started simple and added complexity only to solve a specific problem:

| Step | What we tried | Why | What we learned |
|:-----|:--------------|:----|:----------------|
| 1 | Logistic regression, all 93 features | A simple starting point | It already ranks runs well |
| 2 | L1 and PCA | Many features carry the same information | L1 gives a much simpler model with about the same ranking |
| 3 | GBM (gradient boosted trees) | To learn thresholds and combinations of features | It catches the most failures, mainly lows |
| 4 | Shapley analysis of the GBM | To see why a run was rated risky | It names the main contributors, overall and for each run |

Each model is trained three times, once each for low, high and leak. "Fault" in the figures means the same as "failure" in the text.

### How we compare the models

**ROC-AUC** measures how well a model ranks runs. Pick one run that was followed by the failure and one normal run, both at random: the ROC-AUC is how often the model gives the first one the higher risk. **0.5 is guessing and 1.0 is perfect.** An ROC-AUC of 0.90 means the model gets that comparison right 9 times out of 10.

### Step 1. Start simple: logistic regression

Logistic regression gives each feature one weight and adds them up into a risk score. It is quick to train and a fair test of whether the features contain any warning at all.

They do. With all 93 features, the ROC-AUC on the test data was **0.89 for low, 0.83 for high and 0.88 for leak**.

### Step 2. Deal with overlapping features: L1 and PCA

Many of the 93 features say nearly the same thing. "Hours since the last high" and "runs since the last high" rise and fall together. This is called **collinearity**. The model can still predict, but it can split the credit between the two in many ways, so the weights are hard to interpret.

We tried two remedies:

- **L1** charges a price for every feature the model uses. Features that do not earn their price are dropped, and the ones that remain are still the original readings.
- **PCA** (principal component analysis) blends all the features into new ones, called components, that do not overlap. We kept the 49 components that hold 90% of the variation.

![Three grids of correlations. All 93 features show many dark patches off the diagonal, the 34 features kept by L1 for high show fewer, and the 49 PCA components show none](images/collinearity.png)

**Overlap between the model inputs, before and after.** Each square is the correlation between two inputs, ignoring its sign. Dark means they carry the same information, and the dark diagonal is each input with itself. All 93 features have many dark patches, L1 leaves fewer, and PCA leaves none. For L1, the high model is shown because it kept the most features.

| | Inputs | Pairs with correlation above 0.8 |
|:--|:--|:--|
| All features | 93 | 15 |
| L1: low / high / leak | 16 / 34 / 22 | 1 / 2 / 0 |
| PCA | 49 components | 0 |

PCA removed the overlap completely, and L1 removed most of it. Neither made the ranking clearly better or worse. **We preferred L1 because it is simpler to explain:** it needs only 16 to 34 of the original features, while each PCA component is a mixture of many readings that an engineer cannot check directly on the tool. The cost is 8 fewer failures caught than with all 93 features (99 against 107, in the table below).

### Step 3. Learn more complex patterns: GBM

Logistic regression adds up separate effects. Real tools can be less tidy: a pressure drop might matter only below some level, or only soon after an earlier failure.

A **GBM** builds many small decision trees, each correcting the errors of the ones before it, so it can learn such thresholds and combinations by itself. Overlapping features have little effect on its predictions, so it needs neither L1 nor PCA. It uses the 93 features plus 13 that describe how the shutter opens and closes. The shutter features made little difference to its scores.

## Results

### How well do the models rank the runs?

![ROC curves of the four models for low, high and leak on the test data. All curves are well above the diagonal line for guessing](images/roc-curves.png)

**ROC curves of the four models on the test data.** Each curve shows the share of failures caught as more false alarms are accepted. The closer a curve is to the top left corner, the better. The diagonal is guessing. The GBM is slightly ahead for low, L1 is slightly ahead of it for high, and all three logistic models are ahead of it for leak. The leak curves move in large steps because there are only 15 leaks.

| ROC-AUC on the test data | Low (122 failures) | High (71) | Leak (15) |
|:--|:--|:--|:--|
| Logistic regression, all features | 0.89 | **0.83** | **0.88** |
| Logistic regression, L1 | 0.88 | 0.82 | **0.88** |
| Logistic regression, PCA | 0.89 | 0.80 | **0.88** |
| GBM | **0.91** | 0.80 | 0.82 |
| *Simple rule: the tool's past failure rate* | *0.78* | *0.59* | *0.84* |

No model is best for every failure. The GBM is slightly ahead for low, and logistic regression for high and leak. For low and high, every model clearly beats the simple rule. For leak the lead is small or absent, and 15 failures are too few to be sure.

### How many failures would we catch?

An engineer can check only a small share of runs. So we also asked: if each model flags the 5% of runs it rates riskiest for each failure type, how many failures are among them?

![Bar charts of failures caught by each model with 5% of runs flagged. The GBM catches 88 of 122 lows, 17 of 71 highs and 11 of 15 leaks](images/failures-caught.png)

**Failures caught when each model flags its riskiest 5% of runs, separately for each failure type.** The end of each axis is the total number of failures in the test data. The GBM catches the most lows (88 of 122). All models find highs the hardest.

| Failures caught, 5% of runs flagged per failure type | Low | High | Leak | All |
|:--|:--|:--|:--|:--|
| Logistic regression, all features | 76 of 122 | 20 of 71 | 11 of 15 | 107 of 208 |
| Logistic regression, L1 | 69 | 19 | 11 | 99 |
| Logistic regression, PCA | 76 | 16 | 8 | 100 |
| **GBM** | **88** | 17 | 11 | **116** |
| *Simple rule: the tool's past failure rate* | *about 19* | *12* | *about 3* | *about 34* |

**The GBM caught 72% of the lows (88 of 122) by flagging 5% of the runs.** Highs are the hardest: the best model caught 20 of 71.

### One list for the maintenance team

The three lists differ, so together the GBM's cover about 13% of runs. A maintenance team would probably want one list, so we also made a single ranking.

![Failures caught against the share of runs flagged. At 5% of runs flagged the GBM catches 101 of 208 faults, well above L1, the simple rule and random picking](images/combined-list.png)

**Failures caught from one combined list, riskiest runs first.** The three risks are combined into one ranking. At 5% of runs flagged (circle), the GBM catches 101 of 208 failures. The simple rule ranks runs by their tool's past failure rates. Both models catch many more failures than the rule when few runs are flagged, and the difference shrinks as more runs are flagged.

| The riskiest 5% of runs, one list | Failures caught | Flagged runs per failure |
|:--|:--|:--|
| **GBM** | **101 of 208** | 39 |
| Logistic regression, L1 | 82 | 48 |
| *Simple rule: the tool's past failure rate* | *27* | *148* |
| *Picking runs at random* | *about 10* | *380* |

**The GBM's list holds nearly half of all failures, at roughly ten times the usual rate.** When more runs are flagged, L1 comes close to the GBM.

### Which model would we use?

- **For a simple, transparent model:** logistic regression with L1. It uses few features, and each weight can be read directly.
- **To catch the most failures and explain each one:** the GBM with Shapley analysis.

## What drives the failures the model predicts?

A GBM's hundred or so trees cannot be read directly. **Shapley analysis** solves this by dividing each prediction fairly among the features: how much did each one raise or lower the risk for this run? Averaged over all runs, the same values show which features matter most.

The figures below use plain names for the features in [the table above](#the-93-features-actually-used-in-models). "Distance from normal" ignores direction, and "slope" is how fast a reading rose or fell during a run.

### Low: recent lows are the clearest warning

![Shapley figure for low. The number of lows in the past 7 days and the past rate of lows have the largest effects, and high values raise the risk](images/shapley-low.png)

**What drives the predictions for low.** **Left:** the average size of each feature's Shapley value over all test runs, ignoring its sign, as a share of the total. **Right:** each dot is one run (all the failure runs plus 5,000 random runs with no failure). A dot to the right of 0 means the feature raised that run's predicted risk, and to the left means it lowered it. Red is a high value of the feature, blue a low value. Many lows in the past 7 days and a high past rate of lows raise the risk the most.

Failure history makes up 62% of the total effect. Lower than normal helium pressure over the last 20 runs also raises the risk.

**What it could mean on the floor:** a low is often not a one time event. The period right after a low is when the tool deserves the closest watch, and a repeat may suggest the first cause was not fully fixed. The data has no repair records, so we cannot confirm that.

### High: some tools are prone to it

![Shapley figure for high. The past rate of highs has by far the largest effect, and high values raise the risk](images/shapley-high.png)

**What drives the predictions for high.** Read it like the figure for low. The tool's past rate of highs has by far the largest share, and a high rate raises the risk.

The tool's past rate of highs makes up 22% of the total effect, followed by how recently it had one. Failure history makes up 44% of the total, and beam and chamber readings 26%. A recipe the tool has rarely run also raises the risk.

**What it could mean on the floor:** compare the tools with frequent highs against those with few. The fault message points to the flowcool pump, so that is a reasonable first check.

### Leak: the sensors carry more of the warning

![Shapley figure for leak. Helium pressure in the last run and beam current over the last 5 runs lead, and low values raise the risk](images/shapley-leak.png)

**What drives the predictions for leak.** Read it like the figure for low. Helium pressure in the last run leads, and low pressure raises the risk. Few runs since the last leak raises it strongly, but only for a small number of runs.

Here helium pressure and flow have the largest share of the effect (32%), ahead of beam and chamber readings (26%) and failure history (19%). Low helium pressure in the last run raises the risk, which fits helium escaping from the cooling circuit.

**What it could mean on the floor:** falling or low helium pressure is worth watching as an early sign of a leak. With only 15 leaks in the test data, treat this as a lead to investigate, not a proven rule.

### Explaining a single prediction

This is the part an engineer could use day to day. The model does not only say "this run is risky"; it says why.

![Shapley explanation of one run on tool 03_M02. Five lows in the past 7 days, a high past rate of lows, and a low 1.2 hours earlier raised the risk](images/one-prediction.png)

**Why one run was rated risky.** Read from the bottom, the model's starting point E[f(X)], to the top, its final output f(x) for this run. Each bar is one feature: red raised the risk, blue lowered it. The scale is log odds, where +0.7 about doubles the risk. This run is the low rated riskiest by the model. Repeated and recent lows on the same tool raised its risk score from 0.046% to 2.1%.

This is the low that the model rated riskiest: tool `03_M02`, day 379. The risk score started at 0.046% and rose to 2.1%, about 45 times higher, mainly because:

| What the model saw | Effect on the odds of a low |
|:--|:--|
| 5 lows in the past 7 days | About 3 times higher |
| A past rate of 58 lows per 1,000 operating hours | About 2.4 times higher |
| The last low was 1.2 operating hours earlier | About 1.9 times higher |
| The last low was 5 runs earlier | About 1.5 times higher |

A low did follow before the next run started. In practice, this explanation would tell an engineer that the problem is a repeating one, not a new one.

## Limits of the results

- **Most flagged runs are false alarms.** Failures are rare, so even on the combined 5% list only about 1 run in 39 was followed by one. The scores suit a watch list or the order of maintenance checks, not stopping a tool automatically.
- **Knowing which tool is easier than knowing when.** ROC-AUC compares runs from all tools, so part of a high score comes from recognizing tools that fail often. Predicting the exact timing on a given tool is harder.
- **First failures are harder to predict than repeats.** 78 of the 208 test failures came within 24 hours after another failure, and recent history is a strong clue for those.
- **There are few leaks.** With 15 in the test data, one or two leaks can change the leak scores noticeably.
- **The test data was used more than once.** The models never learned from it, and their settings were chosen on the validation data. But we compared several models on it, so the scores may be slightly optimistic. New data would be the real test.
- **Shapley values explain the model, not the physical cause.** They show where to look first, not what broke.

## Conclusion

The data had no physical units and no repair records, and the failures were rare. Even so, the models found a useful warning signal: **the riskiest 5% of runs contained nearly half of all failures**, about ten times what chance would give, and each prediction came with its reasons.

For a fab, that points to a practical use: rank the tools by current risk, check the top of the list first, and use the explanation to decide where to look. The natural next steps are to test the models on new data and to add repair records, which would show whether the warnings match what technicians found.

## Repository structure

```
ion-mill-fault-prediction/
├── README.md            this page: background, method, results
├── pyproject.toml       Python packages needed
├── poetry.lock          exact package versions
├── poetry.toml          keeps the environment inside this folder
├── notebooks/           the analysis, step by step
├── functions/           Python code shared by the notebooks
├── scripts/             data preparation, run once
├── tests/               automatic checks of the code, on made-up data
├── .github/workflows/   runs the tests on GitHub after every change
├── images/              figures on this page and in notebook 01
├── train/, test/        challenge data (not included, download it first)
└── derived/             prepared data (not included, made by the code)
```

**Short on time?** Open [notebook 03](notebooks/03_final_test.ipynb). It has the whole comparison and the Shapley analysis.

| Notebook | What it does |
|:--|:--|
| [01_explore](notebooks/01_explore.ipynb) | First look at the sensor data |
| [01b_faults](notebooks/01b_faults.ipynb) | The failures: how many, on which tools, and what happens before them |
| [01c_fault_examples](notebooks/01c_fault_examples.ipynb) | Sensor signals around one leak, one low and one high |
| [02a_logistic_all_features](notebooks/02a_logistic_all_features.ipynb) | Step 1: logistic regression on all 93 features |
| [02a-1_logistic_l1](notebooks/02a-1_logistic_l1.ipynb) | Step 2: features chosen by L1 |
| [02a-2_logistic_pca](notebooks/02a-2_logistic_pca.ipynb) | Step 2: features combined by PCA |
| [02c_gbm_all_features](notebooks/02c_gbm_all_features.ipynb) | Step 3: the GBM in detail, with Shapley analysis |
| [03_final_test](notebooks/03_final_test.ipynb) | **All models compared, and the predictions explained** |

The notebooks are saved with their results, so you can read them on GitHub without running anything. [feature_legend.md](notebooks/feature_legend.md) explains the feature names.

## How to run it

You need Python 3.12 or 3.13, [Poetry](https://python-poetry.org/docs/#installation), and about 35 GB of free disk space.

**1. Install the packages.** From this folder:

```bash
poetry install
```

**2. Get the data.** Download it from the [PHM Society 2018 Data Challenge](https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2018-b/phm-data-challenge-6/) and place the files like this:

```
train/
├── 01_M01_DC_train.csv          one sensor file per tool, 20 in all
├── ...
└── train_faults/
    ├── 01_M01_train_fault_data.csv    one failure log per tool
    └── ...
test/                            the challenge's own test files
```

`test/` is used only in `01_explore`, to list the files. The models are trained and scored on `train/`, because only those files come with failure logs we can check against.

**3. Prepare the data.** Run these once, in this order. They read all the raw files, so they are slow the first time:

```bash
poetry run python scripts/01_build_runs.py
```

```bash
poetry run python -c "from functions.featurize import load_data; load_data()"
```

```bash
poetry run python scripts/02_shutter_features.py
```

**4. Open the notebooks:**

```bash
poetry run jupyter lab notebooks
```

Run `02a-1` before `02a-2`, which reads the predictions that `02a-1` saves.

**Run the tests.** They use small made-up records, so they do not need the challenge data:

```bash
poetry run pytest
```
