# Insight adaptive braking and response logging

The observer predicts how much the car will slow after an already transmitted ACC command. It makes a prediction before reading the later motion and learns from completed braking events. On a signed-offset Insight the controller can use a validated copy of that map on a later start. This build changes active braking.

## How the corrections work

The moving controller reevaluates permission every 10 ms and computes a correction on the 20 ms ACC sends. It requires valid longitudinal control, signed-offset authority, moving PID operation, negative model, planner and control requests, and consistent speeds below 2.65 m/s. The model, plan and control messages must be fresh. Loss of authority or valid intent clears the moving history, integral and correction, including between sends. A confirmed transition to stopping can briefly preserve the live share as described below.

- Live feedback compares raw and filtered speed loss over 200 ms with the speed loss requested about 260 ms earlier. A 0.055 m/s² deadband avoids integrating small errors. Extra effort builds for a shortfall and unwinds for excessive braking.
- The historical correction uses speed and command cells with at least three events across two drives. Only supported neighbors can contribute. It requires a previously asserted brake request, both speeds at least 1 mph, a command between −2.0 and −0.2 m/s², pitch within ±0.025 rad and no joint stop vote. Its target is bounded by the measured shortfall from the preceding send and 0.16 m/s². The contribution slews back down as the shortfall disappears.
- Live and historical corrections share 0.30 m/s² with the existing timed creep adjustment. The moving correction tapers near rest and the upper speed boundary. It never weakens the underlying braking request. Stopping recovery and hold have separate bounds.
- When moving PID hands off to confirmed stopping below 1 mph, the controller can ease a reduction in an existing brake command. Both targets must remain below −0.01 m/s², both stop votes must agree, and moving eligibility and brake engagement must persist. Only the positive live portion of the previous correction can carry over. Each 20 ms send removes at least 0.018 m/s² from the remaining allowance, so even the full 0.30 lasts at most 17 sends. Any stopping recovery counts toward the same amount. The handoff cannot command stronger braking than the previous send or reduce native braking. It ends on loss of eligibility, including at standstill. It never renews the hold timer.

At startup, card reads the saved checkpoint once before the control loop. This path requires the same Git commit and a valid checkpoint at most 30 days old. Replay ignores the device file. A missing or rejected checkpoint leaves live feedback available. A new build needs its own eligible history. The worker continues learning from actual transmitted commands during the drive. There is no in-drive file refresh or dependency on the worker staying alive.

In a full-rate log, look for `insightBrakePrior` at startup and `insightBrakeAdaptive` during applied moving correction. The latter reports filtered speed in m/s, the ramped historical term, net feedback and total moving trim in m/s². A positive trim adds braking. The components exclude the timed creep adjustment, stopping handoff and hold. To inspect the handoff, compare the transmitted ACC commands across the PID to stopping transition. A transmitted command alone cannot isolate the contribution from live feedback. These are sampled diagnostic messages, so short corrections can be missed.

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
| `kind = skipped` | Best-effort worker failure record with an exception type |
| `grid` | Keyed by speed and effort indices. Each cell includes mph, signed command, median residual, spread, baseline, prediction, blend weight and support counts. |
| `windows`, `means` | Number of accepted windows and mean planner request, carControl request, transmitted command, measured response, prediction, errors and weight. MAE fields compare the same measurements against the fixed map, learned prediction and plan. |

Start at the latest complete snapshot. Replace individual grid entries with those from subsequent brake records in order. Full snapshots recover earlier dropped updates. A weight of zero uses the fixed estimate. Weight describes blending, not a probability. Errors use measured minus predicted or measured minus plan. Acceleration, residuals, spread and errors are in m/s².

The worker atomically replaces `/data/insight_brake_shadow/state.json` after each completed event. It keeps bounded votes and a source-time cursor for same-build continuity. A build change or incompatible state starts empty. A stalled worker, interrupted drive, unavailable logs, dropped messages or missing upload can leave gaps. A final event without enough release time to commit can be lost. An unsaved state can still appear in the route if its diagnostic was delivered.

## Measurement

- Use ordered 0x1DF sends on bus 1 with a byte-identical return on bus 129 within 20 ms. Require recent control, plan, CAN speed and vehicle state. Record planner acceleration, incoming carControl acceleration and the final decoded ACC acceleration separately. The latter already includes the controller's low-speed compensation and any extra demand from #27.
- Require active PID braking with standstill released, negative requests and inactive gas. Skip driver input, reported regen, hold, known faults, invalid motion and interruptions. Skip large or changing pitch and command transitions. Motion records can reflect blended braking and grade. They cannot identify friction torque by themselves.
- After 300 ms of continuous eligible history, predict about every 100 ms at filtered speeds from 0.5 mph up to 2.65 m/s (5.93 mph), with a raw speed floor of 0.5 mph at the anchor. Consider commands from −2.0 through −0.2 m/s². Compare the raw speed slope between +160 and +360 ms with filtered speed slope and acceleration near +380 ms. Abort a pending label on a gap or loss of eligibility. A final stop or an early reapplication may yield no label.
- The reference prediction is the transmitted command plus a fixed speed-dependent loss. The map learns measured acceleration minus this reference, in m/s². A positive residual means less braking than predicted. The planner tracking error is a separate diagnostic. No reverse mapping to a brake command is attempted.
- Give each event one median vote per speed and command cell. Group interruptions of at most one second into the same event. Use at most the latest 512 labels per cell in one event. Bound each vote to ±1 m/s² and keep at most 32 votes per cell from the last 20 drives with saved events. Interpolate adjacent cell medians. Reduce their influence with low support, few independent drives, spread or age. Fade the learned term from 2.05 to 2.65 m/s. The thresholds are research assumptions.

## Tests

Run `python -m pytest openpilot/sunnypilot/selfdrive/car/tests/test_insight_brake_shadow.py openpilot/sunnypilot/selfdrive/car/tests/test_insight_brake_prior.py openpilot/system/manager/test/test_insight_shadow.py` in the project environment. Test prediction accuracy, log recovery, process failure and active correction separately. Run the Honda controller and safety tests in the pinned opendbc checkout as well. Offline tests cannot establish device timing or a stopping benefit.
