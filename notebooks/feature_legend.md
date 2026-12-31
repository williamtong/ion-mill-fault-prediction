# Feature legend

Each row of the model table is a check of the tool just before it starts a wafer run. There are 90 features (`X`) in 5 groups, plus the answer and bookkeeping columns (`info`).

## How to read the values

- **To get a plain number** says how to undo the log scale. For example, `np.expm1(1.71)` is 4.5 hours.
- **Operating hours** count only time spent processing wafers. **Calendar** time includes idle time.
- **Typical deviations** compare a reading with the previous 50 times the same tool ran the same recipe step. 0 is normal, -3 is well below normal, and values are capped at -20 and 20.
- A wafer run has several recipe steps. For mean and slope, the most unusual step is used and its sign is kept. For scatter, dip and spike, the highest value is used, and positive means larger than usual.
- If the previous wafer run had no usable step, `_last` keeps the most recent earlier value, looking back up to 5 wafer runs.

## The answer and bookkeeping columns (`info`)

These are not given to the model as features.

| Column | Meaning |
|---|---|
| `y` | **What the model predicts.** The first fault in the window: 0 = none, 1 = low, 2 = high, 3 = leak. These are category codes, not amounts |
| `tool` | Tool name |
| `t0` | Time the wafer run starts, in seconds from an arbitrary start |
| `part` | training, validation, final test, or dropped |
| `event` | Tool and time of the fault behind `y`. Blank if none |
| `quiet` | True if no fault of any type was logged in the 24 hours before this wafer run |

## History (21 features)

What faults this tool has had. Only faults logged before this wafer run starts are counted.

| Feature | Meaning | To get a plain number |
|---|---|---|
| `history_log_hours_since_low` | Operating hours since the last low pressure fault. If there has not been one, hours since the record began | `np.expm1(x)` |
| `history_never_low` | 1 if this tool has not had a low pressure fault yet in the record, otherwise 0 | as is |
| `history_low_past_1d` | Number of low pressure faults in the past 1 calendar day | `np.expm1(x)` |
| `history_low_past_7d` | Number of low pressure faults in the past 7 calendar days | `np.expm1(x)` |
| `history_low_past_30d` | Number of low pressure faults in the past 30 calendar days | `np.expm1(x)` |
| `history_log_rate_low` | Low pressure faults per operating hour so far: (count + 0.5) / (hours + 500). The extra 0.5 and 500 keep early values from being extreme | `np.exp(x)` |
| `history_log_hours_since_high` | Operating hours since the last high pressure fault. If there has not been one, hours since the record began | `np.expm1(x)` |
| `history_never_high` | 1 if this tool has not had a high pressure fault yet in the record, otherwise 0 | as is |
| `history_high_past_1d` | Number of high pressure faults in the past 1 calendar day | `np.expm1(x)` |
| `history_high_past_7d` | Number of high pressure faults in the past 7 calendar days | `np.expm1(x)` |
| `history_high_past_30d` | Number of high pressure faults in the past 30 calendar days | `np.expm1(x)` |
| `history_log_rate_high` | High pressure faults per operating hour so far: (count + 0.5) / (hours + 500). The extra 0.5 and 500 keep early values from being extreme | `np.exp(x)` |
| `history_log_hours_since_leak` | Operating hours since the last leak. If there has not been one, hours since the record began | `np.expm1(x)` |
| `history_never_leak` | 1 if this tool has not had a leak yet in the record, otherwise 0 | as is |
| `history_leak_past_1d` | Number of leaks in the past 1 calendar day | `np.expm1(x)` |
| `history_leak_past_7d` | Number of leaks in the past 7 calendar days | `np.expm1(x)` |
| `history_leak_past_30d` | Number of leaks in the past 30 calendar days | `np.expm1(x)` |
| `history_log_rate_leak` | Leaks per operating hour so far: (count + 0.5) / (hours + 500). The extra 0.5 and 500 keep early values from being extreme | `np.exp(x)` |
| `history_last_was_low` | 1 if the most recent fault of any type was a low pressure fault, otherwise 0 | as is |
| `history_last_was_high` | 1 if the most recent fault of any type was a high pressure fault, otherwise 0 | as is |
| `history_last_was_leak` | 1 if the most recent fault of any type was a leak, otherwise 0 | as is |

## Wear (10 features)

Age of parts and recent workload.

| Feature | Meaning | To get a plain number |
|---|---|---|
| `wear_counter1` | Counter for grid assembly usage (ETCHSOURCEUSAGE), at the end of the previous wafer run. Standardized by the organizers, so compare within one tool only | as is |
| `wear_log_hours_since_reset1` | Operating hours since the grid assembly usage (ETCHSOURCEUSAGE) counter last dropped back down (part probably replaced). If no drop has been seen, hours since the record began | `np.expm1(x)` |
| `wear_counter2` | Counter for chamber shields usage 1 (ETCHAUXSOURCETIMER), at the end of the previous wafer run. Standardized by the organizers, so compare within one tool only | as is |
| `wear_log_hours_since_reset2` | Operating hours since the chamber shields usage 1 (ETCHAUXSOURCETIMER) counter last dropped back down (part probably replaced). If no drop has been seen, hours since the record began | `np.expm1(x)` |
| `wear_counter3` | Counter for chamber shields usage 2 (ETCHAUX2SOURCETIMER), at the end of the previous wafer run. Standardized by the organizers, so compare within one tool only | as is |
| `wear_log_hours_since_reset3` | Operating hours since the chamber shields usage 2 (ETCHAUX2SOURCETIMER) counter last dropped back down (part probably replaced). If no drop has been seen, hours since the record began | `np.expm1(x)` |
| `wear_log_idle_minutes` | Minutes between the end of the previous wafer run and the start of this one | `np.expm1(x)` |
| `wear_log_hours_since_long_stop` | Operating hours since the tool last sat idle for more than 4 hours. If it has not, hours since the record began | `np.expm1(x)` |
| `wear_position_in_batch` | Position in the batch. 0 is the first wafer run, 1 the second. Capped at 10 | as is |
| `wear_conditioning_wafer` | 1 if this looks like a conditioning wafer run (first in the batch and stage 1), otherwise 0 | as is |

## Recipe (3 features)

What is about to run.

| Feature | Meaning | To get a plain number |
|---|---|---|
| `recipe_log_usual_minutes` | Usual processing minutes for the recipe about to run (median of its last 20 uses on this tool) | `np.expm1(x)` |
| `recipe_log_times_used` | Number of times this tool has already run this recipe | `np.expm1(x)` |
| `recipe_log_hours_since_used` | Calendar hours since this tool last started a wafer run with this recipe. Blank the first time | `np.expm1(x)` |

## Pressure (23 features)

Helium pressure and flow on wafer runs that have already finished.

| Feature | Meaning | To get a plain number |
|---|---|---|
| `pressure_pressure_mean_last` | Helium pressure, average level: previous wafer run | typical deviations, 0 = normal |
| `pressure_pressure_mean_avg5` | Helium pressure, average level: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_mean_size5` | Helium pressure, average level: how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `pressure_pressure_mean_avg20` | Helium pressure, average level: average of the last 20 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_mean_conditioning` | Helium pressure, average level: most recent conditioning wafer run | typical deviations, 0 = normal |
| `pressure_pressure_slope_last` | Helium pressure, slope (rising or falling during a step): previous wafer run | typical deviations, 0 = normal |
| `pressure_pressure_slope_avg5` | Helium pressure, slope (rising or falling during a step): average of the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_slope_size5` | Helium pressure, slope (rising or falling during a step): how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `pressure_pressure_slope_avg20` | Helium pressure, slope (rising or falling during a step): average of the last 20 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_slope_conditioning` | Helium pressure, slope (rising or falling during a step): most recent conditioning wafer run | typical deviations, 0 = normal |
| `pressure_pressure_scatter_last` | Helium pressure, scatter around the fitted line: previous wafer run | typical deviations, 0 = normal |
| `pressure_pressure_scatter_avg5` | Helium pressure, scatter around the fitted line: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_scatter_worst5` | Helium pressure, scatter around the fitted line: largest value in the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_dip_last` | Helium pressure, largest drop below the fitted line: previous wafer run | typical deviations, 0 = normal |
| `pressure_pressure_dip_avg5` | Helium pressure, largest drop below the fitted line: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_dip_worst5` | Helium pressure, largest drop below the fitted line: largest value in the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_spike_last` | Helium pressure, largest rise above the fitted line: previous wafer run | typical deviations, 0 = normal |
| `pressure_pressure_spike_avg5` | Helium pressure, largest rise above the fitted line: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_pressure_spike_worst5` | Helium pressure, largest rise above the fitted line: largest value in the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_flow_mean_last` | Helium flow, average level: previous wafer run | typical deviations, 0 = normal |
| `pressure_flow_mean_avg5` | Helium flow, average level: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `pressure_flow_mean_size5` | Helium flow, average level: how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `pressure_flow_mean_avg20` | Helium flow, average level: average of the last 20 wafer runs | typical deviations, 0 = normal |

## Plasma (33 features)

Beam and chamber readings on wafer runs that have already finished.

| Feature | Meaning | To get a plain number |
|---|---|---|
| `plasma_beam_mean_last` | Beam current, average level: previous wafer run | typical deviations, 0 = normal |
| `plasma_beam_mean_avg5` | Beam current, average level: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_beam_mean_size5` | Beam current, average level: how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `plasma_beam_mean_avg20` | Beam current, average level: average of the last 20 wafer runs | typical deviations, 0 = normal |
| `plasma_beam_slope_last` | Beam current, slope (rising or falling during a step): previous wafer run | typical deviations, 0 = normal |
| `plasma_beam_slope_avg5` | Beam current, slope (rising or falling during a step): average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_beam_slope_size5` | Beam current, slope (rising or falling during a step): how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `plasma_beam_slope_avg20` | Beam current, slope (rising or falling during a step): average of the last 20 wafer runs | typical deviations, 0 = normal |
| `plasma_beam_scatter_last` | Beam current, scatter around the fitted line: previous wafer run | typical deviations, 0 = normal |
| `plasma_beam_scatter_avg5` | Beam current, scatter around the fitted line: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_beam_scatter_worst5` | Beam current, scatter around the fitted line: largest value in the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_suppressor_mean_last` | Suppressor current, average level: previous wafer run | typical deviations, 0 = normal |
| `plasma_suppressor_mean_avg5` | Suppressor current, average level: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_suppressor_mean_size5` | Suppressor current, average level: how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `plasma_suppressor_mean_avg20` | Suppressor current, average level: average of the last 20 wafer runs | typical deviations, 0 = normal |
| `plasma_suppressor_slope_last` | Suppressor current, slope (rising or falling during a step): previous wafer run | typical deviations, 0 = normal |
| `plasma_suppressor_slope_avg5` | Suppressor current, slope (rising or falling during a step): average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_suppressor_slope_size5` | Suppressor current, slope (rising or falling during a step): how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `plasma_suppressor_slope_avg20` | Suppressor current, slope (rising or falling during a step): average of the last 20 wafer runs | typical deviations, 0 = normal |
| `plasma_suppressor_scatter_last` | Suppressor current, scatter around the fitted line: previous wafer run | typical deviations, 0 = normal |
| `plasma_suppressor_scatter_avg5` | Suppressor current, scatter around the fitted line: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_suppressor_scatter_worst5` | Suppressor current, scatter around the fitted line: largest value in the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_chamber_mean_last` | Chamber pressure, average level: previous wafer run | typical deviations, 0 = normal |
| `plasma_chamber_mean_avg5` | Chamber pressure, average level: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_chamber_mean_size5` | Chamber pressure, average level: how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `plasma_chamber_mean_avg20` | Chamber pressure, average level: average of the last 20 wafer runs | typical deviations, 0 = normal |
| `plasma_chamber_slope_last` | Chamber pressure, slope (rising or falling during a step): previous wafer run | typical deviations, 0 = normal |
| `plasma_chamber_slope_avg5` | Chamber pressure, slope (rising or falling during a step): average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_chamber_slope_size5` | Chamber pressure, slope (rising or falling during a step): how unusual on average over the last 5 wafer runs, ignoring direction | typical deviations, 0 = normal |
| `plasma_chamber_slope_avg20` | Chamber pressure, slope (rising or falling during a step): average of the last 20 wafer runs | typical deviations, 0 = normal |
| `plasma_chamber_scatter_last` | Chamber pressure, scatter around the fitted line: previous wafer run | typical deviations, 0 = normal |
| `plasma_chamber_scatter_avg5` | Chamber pressure, scatter around the fitted line: average of the last 5 wafer runs | typical deviations, 0 = normal |
| `plasma_chamber_scatter_worst5` | Chamber pressure, scatter around the fitted line: largest value in the last 5 wafer runs | typical deviations, 0 = normal |
