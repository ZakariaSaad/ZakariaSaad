# Insight low-speed braking and response logging

The signed-offset Honda Insight uses a speed and demand map, live feedback and a separate brake engagement decision. The log worker still predicts the response to transmitted commands and learns from completed events. Its saved map is diagnostic only. Brake feedback starts cold on every drive. Gas and wind learners keep their existing persistence.

## Moving brake control

- The existing response envelope requires valid controls and signed-offset authority, consistent moving speeds below 2.65 m/s, valid pitch and no driver or fault override. The response blends back to native over the upper 0.60 m/s. The 250 ms planner actuator delay is unchanged.
- The timed no-lead creep adjustment from #27 still acts before the map, increasing demand by 0.05 m/s² per eligible 200 ms up to 0.30 m/s². The additional map term peaks at 0.17 m/s² near 0.55 m/s and 0.40 m/s² demand. It vanishes by 1.25 m/s, at or below 0.10 m/s² demand and from 1.50 m/s² demand up.
- The bounded bias compares measured acceleration with the original request from 25 ACC sends earlier (500 ms). That history excludes creep and map corrections. This is a feedback reference interval, separate from actuator delay.
- With fresh slowing model and planner requests, an existing brake request or measured acceleration more than 0.04 m/s² above plan lets brake selection ignore gas alpha. Continuing braking below −0.06 m/s² gets an additional 0.04 m/s² release margin. Otherwise selection uses the usual pedal force so adequate coasting can continue. With both stop votes and moving deceleration, the controller suppresses positive signed gas while allowing zero and negative signed gas.

## Live correction and transfers

Moving PID feedback checks permission every 10 ms and updates at 50 Hz. It requires negative model, plan and control requests. Stale intent, withdrawn authority or an invalid state clears eligibility even between sends.

- Live feedback compares raw and filtered speed loss over 200 ms with the speed loss requested about 260 ms earlier. A 0.055 m/s² deadband avoids integrating small errors. Extra effort builds for a shortfall and unwinds for excessive braking. Feedback and timed creep share up to 0.50 m/s² in moving PID. The live term tapers near rest and the upper speed boundary.
- On confirmed stopping below 1 mph, only live correction can carry over. Both targets must remain below −0.01 m/s² and both stop votes must agree. Carry can only soften release of an existing brake command. The separate 0.30 m/s² allowance counts creep and stopping recovery and unwinds by at least 0.018 m/s² per send. It cannot renew a hold.
- A near-rest hold opens a 1.3 s departure window. With both motion requests positive, both stop votes clear and a PID launch, the controller can track the previously applied brake output. Faster integral release requires planner and control requests above 0.10 m/s² for at least five consecutive sends with at least 0.044704 m/s of requested speed gain. Until then the stored integral follows the normal 0.02 m/s² unwind per send.
- When both stop votes return with both targets below −0.01 m/s² during that window, a still-positive PID request uses a local stopping request for that tick. For 300 ms after launch intent, renewed acquisition can retain brake engagement and bound release from commands below −0.60 m/s². The input model, plan and carControl messages remain unchanged.

Look for `insightBrakeAdaptive` in full-rate logs. It samples speed, prior (zero), feedback and total moving trim. Timed creep, stopping carry and hold are separate. Short corrections can fall between samples. Compare ACC packets across PID and stopping to inspect each transfer.

## Validation limits

This changes active braking. Offline replays showed a near-stop tracking regression under a common stopping target and two missed sustained stops under reduced simulated brake effectiveness. Mild positive intent before a hold can still produce brief propulsion. Early response after reacquisition has limited empirical coverage. Review these cases and validate independently before vehicle testing.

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
