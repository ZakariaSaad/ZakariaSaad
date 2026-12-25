# Insight brake response shadow learner

The observer asks how much the car will slow after a specific ACC command. It makes a prediction before seeing the later motion and learns only from completed braking events. The values are for research. They cannot change an actuator request.

## Isolation and scope

On device, the manager starts a low-priority process offroad after an Insight drive with openpilot longitudinal control. After a ten-second delay it reads closed `rlog.zst` segments for `CurrentRoute` in the local log root. It checks the recorded build against the running build, requires the signed-offset Insight profile, and checks recorded Panda authority. An incompatible profile or missing evidence can yield no data. The process has no live subscriptions, publisher, CAN sender or Params writes. The manager stops it when going onroad.

Only the local file `/data/insight_brake_shadow/state.json` and its temporary replacement belong to this observer. No controller reads them. Map and progress are replaced together after each processed segment. A new software commit or incompatible state starts a fresh map. A repeated invocation for the same route skips completed segments. A shutdown can discard an unfinished brake event or leave the route partially processed. Only the current route is scanned. There is no background queue, cloud upload, or automatic backfill of missed drives.

## Measurement

- Use ordered 0x1DF sends on bus 1 with a byte-identical return on bus 129 within 20 ms. Require recent control, plan, CAN speed and vehicle state. Record planner acceleration, incoming carControl acceleration and the final decoded ACC acceleration separately. The latter already includes the controller's low-speed compensation and any extra demand from #27.
- Require active PID braking with standstill released, negative requests and inactive gas. Skip driver input, reported regen, hold, known faults, invalid motion and interruptions. Skip large or changing pitch and command transitions. Motion records can reflect blended braking and grade. They cannot identify friction torque by themselves.
- After 300 ms of continuous eligible history, predict about every 100 ms at filtered speeds from 0.5 mph up to 2.65 m/s (5.93 mph), with a raw speed floor of 0.5 mph at the anchor. Consider commands from −2.0 through −0.2 m/s². Compare the raw speed slope between +160 and +360 ms with filtered speed slope and acceleration near +380 ms. Abort a pending label on a gap or loss of eligibility. A final stop or an early reapplication may yield no label.
- The reference prediction is the transmitted command plus a fixed speed-dependent loss. The map learns measured acceleration minus this reference, in m/s². A positive residual means less braking than predicted. The planner tracking error is a separate diagnostic. No reverse mapping to a brake command is attempted.
- Give each event one median vote per speed and command cell. Group interruptions of at most one second into the same event. Bound each vote to ±1 m/s² and keep at most 32 votes per cell from the last 20 processed drives. Interpolate adjacent cell medians. Reduce their influence with low support, few independent drives, spread or age. Fade the learned term from 2.05 to 2.65 m/s. The thresholds are research assumptions.

## Reading the JSON

| Entry | Meaning |
|---|---|
| `route`, `segment`, `commit` | Last processed segment and software version |
| `grid` | Occupied cell centers in mph and signed m/s², residual median, spread, baseline and learned prediction, event and drive counts, and blend weight |
| `model` | Version, drive counter and bounded votes for future predictions |
| `counts` | Per-route frames, exclusions, interrupted predictions, scored windows and committed events. Some counters overlap. |
| `recent` | Up to 200 scored windows of this drive. Time is monotonic seconds, speed is m/s and pitch is radians. Errors use measured minus predicted or measured minus plan. Support counts refer to the nearest cell. |

A weight of zero falls back to the fixed estimate. Weight is a blending coefficient, not a probability. The grid shows current estimates. Each recent prediction uses only the history available at that point. Treat nearby overlapping windows as correlated and compare errors averaged within each event first.

## Tests

Run `python -m pytest openpilot/sunnypilot/selfdrive/car/tests/test_insight_brake_shadow.py` in the project environment. Checks cover delayed labels, interrupted eligibility, echo pairing, state recovery, event voting, ageing, interpolation, drive boundaries and the manager gate. Assess prediction accuracy and unchanged commands separately. A favorable prediction result alone cannot establish a stopping benefit.
