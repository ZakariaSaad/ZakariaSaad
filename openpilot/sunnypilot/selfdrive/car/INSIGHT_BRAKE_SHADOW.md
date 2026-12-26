# Insight brake response and tracking observers

Two observers run in the existing optional process. The long-term learner measures how the car responds to commands that have already been sent, with separate records for brake-off motion and response timing. The short-term learner estimates how much the car deviates from recent requests within the current maneuver. Neither can send a command. Both use the time recorded in the log, so a marker timestamp does not describe when a live controller could intervene.

## Running on-road

The device manager launches a separate, optional worker for on-road Insight drives with openpilot longitudinal control. The worker checks the build and signed-offset profile in the route and requires recorded Panda authority for learning. It follows the current segment's growing `rlog.zst` read-only. It waits at temporary EOF, tolerates incomplete record boundaries and reorders up to one second of sensor data (at most 2,048 rows). If data arrives too late or the queue fills, the worker skips the remainder of that segment and resumes at the next one. Logged event times drive the estimator. Compression, scheduling, reordering and the observation window delay reports.

On Linux the worker caps additional virtual address space at 128 MiB above its inherited mappings. The worker has no live messaging subscriptions, actuator publisher, parameter writes or callbacks into controls. It uses the lowest nice priority and requests idle scheduling where available. It emits only diagnostics through the existing nonblocking log transport. It ignores log messages on input. Reading, decompressing and logging still consume device resources.

The manager tracks this optional worker's actual PID, running state and exit status. It never requires the worker for engagement or waits for it on a manager tick. Final manager cleanup waits at most 100 ms for this worker after requesting termination. A failed launch or worker exit disables observation for the remainder of that on-road interval. Normal supervision of all required processes stays intact.

## Getting the learned map from a route

Look in full-rate `logMessage` records. Decode the JSON and select `msg.event == "insightBrakeShadow"`. A route link gives access once the relevant full-rate segments are uploaded and available. The normal uploader policy is unchanged. These diagnostics are absent from qlogs.

| Field | Meaning |
|---|---|
| `version`, `drive`, `t` | Record format, learning drive number, monotonic source time in seconds |
| `kind = snapshot` | Complete occupied grid and diagnostic counters on first eligible stream data and every 30 seconds of observed data |
| `kind = brake` | Updated cells and event means after each scored braking event ends |
| `kind = context` | Full summary of completed stop, brake-off and delay observations, also present in snapshots |
| `kind = tracking` | Moving estimate, most recent command and intent, speed change error, prior support and hypothetical physical correction. At most four per second |
| `kind = roll` | First confirmed increase in speed during each continuous stop and brake state |
| `kind = skipped` | Best-effort worker failure record with an exception type |
| `grid` | Keyed by speed and effort indices. Each cell includes mph, signed command, median residual, spread, baseline, prediction, blend weight and support counts. |
| `windows`, `means` | Number of accepted windows and mean planner request, carControl request, transmitted command, measured response, prediction, errors and weight. MAE fields compare the same measurements against the fixed map, learned prediction and plan. |

Start at the latest complete snapshot. Replace individual grid entries with those from subsequent brake records in order. Full snapshots recover earlier dropped updates. A weight of zero uses the fixed estimate. Weight describes blending, not a probability. Errors use measured minus predicted or measured minus plan. Acceleration, residuals, spread and errors are in m/s².

The worker atomically replaces `/data/insight_brake_shadow/state.json` after completed events. State format 2 keeps bounded votes and a source-time cursor for same-build continuity. A build change or incompatible state starts empty. The additive diagnostic fields keep the existing version 1 envelope. Consumers should ignore unfamiliar record kinds and fields. A stalled worker, interrupted drive, unavailable logs, dropped messages or missing upload can leave gaps. In-progress windows and votes are never checkpointed. An unsaved state can still appear in the route if its diagnostic was delivered.

## Long-term brake effectiveness

- Use ordered 0x1DF sends on bus 1 with a byte-identical return on bus 129 within 20 ms. Require recent control, plan, CAN speed and vehicle state. Record planner acceleration, incoming carControl acceleration and the final decoded ACC acceleration separately. The latter already includes the controller's low-speed compensation and any extra demand from #27.
- Require active PID braking with standstill released, negative requests and inactive gas. Skip driver input, reported regen, hold, known faults, invalid motion and interruptions. Skip large or changing pitch and command transitions. Motion records can reflect blended braking and grade. They cannot identify friction torque by themselves.
- After 300 ms of continuous eligible history, predict about every 100 ms at filtered speeds from 0.5 mph up to 2.65 m/s (5.93 mph), with a raw speed floor of 0.5 mph at the anchor. Consider commands from −2.0 through −0.2 m/s². Compare the raw speed slope between +160 and +360 ms with filtered speed slope and acceleration near +380 ms. Abort a pending label on a gap or loss of eligibility. A final stop or an early reapplication may yield no label.
- The reference prediction is the transmitted command plus a fixed speed-dependent loss. The map learns measured acceleration minus this reference, in m/s². A positive residual means less braking than predicted. The planner tracking error is a separate diagnostic. No reverse mapping to a brake command is attempted.
- Give each event one median vote per speed and command cell. Group interruptions of at most one second into the same event. Use at most the latest 512 labels per cell in one event. Bound each vote to ±1 m/s² and keep at most 32 votes per cell from the last 20 drives with saved events. Interpolate adjacent cell medians. Reduce their influence with low support, few independent drives, spread or age. Fade the learned term from 2.05 to 2.65 m/s. The thresholds are research assumptions.

## Additional long-term observations

These groups never train the brake-effectiveness grid. Each key receives one vote per group of observations separated by at most one second, using at most 128 recent values per group. The summary reports mean, median, standard deviation, event count and drive count. Retention is the same 32 votes and 20 drives as the grid.

| Key | Interpretation |
|---|---|
| `stop_on`, `stop_off` | Fraction of observed sub-1-mph stop events with a confirmed rise, grouped by brake request bit. The mean is the fraction. A single rise survives a subsequent stationary hold. Counts include holds without a rise. |
| `coast_i`, `offset_i` | Median signed tracking error in m/s² during stable brake-off motion, grouped by the nearest speed index. The first group requires the inactive gas word −30000. The second requires a signed wire word between −128 and 0 throughout. An offset word can represent positive pedal demand. |
| `delay_onset`, `delay_reapply` | Median observed seconds to additional slowing after a brake edge. Reapplication requires another brake request within the last second of continuous eligible history. |

Speed indices run from 0 to 9 for 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 5 and 6 mph. Brake-off votes require a consistent gas category, absolute pitch at most 0.025 rad, pitch change below 0.006 rad, command change at most 0.25 m/s² and error within ±1 m/s². Other observations can still generate diagnostic records. An observed shortfall cannot determine by itself whether a brake request was appropriate.

The delay proxy needs at least 140 ms of preceding inactive gas without a brake request, vehicle speed at least 1 mph and sufficiently stable pitch. It looks for agreement between raw and filtered slopes and additional deceleration relative to the preceding raw-speed slope. The accepted interval is 100–800 ms. Interrupted or unresolved edges contribute no delay vote. This selection favors sustained, measurable responses. Brake pressure, friction torque and isolated actuator latency are unobserved.

## Short-term tracking

An exact `longitudinalPlan.modelMonoTime` match identifies the model action. Reject missing, stale or conflicting intent. The monitor retains zero speed and stopping mode while continuing to require valid control, vehicle state, longitudinal authority and a matching CAN return. It resets across interruptions, intent changes and brake transitions. It never restores its short-term estimate from disk.

- **Moving.** Require negative planner, model and incoming control requests with stop intent clear. Compare a trailing 300 ms change in raw and filtered speed to the speed change implied by the earlier mean planner request, limited at zero speed. Align with a 260 ms lag, the midpoint of the stable raw-speed measurement. Update approximately every 100 ms. The short-term estimate smooths the signed acceleration error with a 300 ms time constant, clips observations to ±1 m/s² and fades from 2.05 to 2.65 m/s. The speed endpoints must be at least 0.5 mph. This lag and these thresholds are research assumptions.
- **Stop.** Require both stop flags and Honda STANDSTILL throughout the observation. Count an increase of at least 0.20 mph over approximately 300 ms in both raw and filtered speed, with endpoints at or below 1 mph. The acceleration request can briefly be positive. This marker can miss cases without a standstill command. A marker alone does not identify a traffic signal or establish driver intent.

For `tracking` and `roll`, `speed`, `raw`, `projected` and `delta_v` use m/s. The model velocity forecast at about 1.91 s is included for context only. For moving data, `delta_v` is measured minus expected speed change. For a roll it is the smaller measured rise. `error` divides this by the actual `interval` in seconds. `estimate` is the smoothed moving error or the observed rate of rise on a roll. `correction` is the negative part needed to offset a positive estimated physical shortfall, bounded to [−1, 0] m/s². It is a diagnostic quantity with no conversion to a Honda command. It does not accumulate across stops.

`prior` records the response-map prediction minus the current plan for in-range brake commands, or the previous median from the matching brake-off group. Unsupported brake grid cells can fall back to the fixed map. `prior_events` and `prior_drives` describe support. A missing comparison is null. Do not add the prior and the short-term estimate together.

## Tests

Run `python -m pytest openpilot/sunnypilot/selfdrive/car/tests/test_insight_brake_{shadow,tracking}.py openpilot/system/manager/test/test_insight_shadow.py` in the project environment. Test prediction accuracy, log recovery, process failure and command isolation separately. Offline tests cannot establish device timing or a stopping benefit.
