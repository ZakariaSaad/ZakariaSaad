# Offline Insight brake diagnostics

Pass a single contiguous, time-ordered 50 Hz simulation window to `score_braking`. Use seconds, m/s, signed m/s² (negative for slowing) and optional lead clearance in meters. Supply the decoded brake request bit separately from the signed command. Keep STANDSTILL, gas and actual motion separate when interpreting the results. Split windows at missing data. The scorer rejects irregular spacing.

Run the synthetic checks from the repository root.

```sh
python -m unittest discover -s tools/insight_approach -p 'test_*.py'
```

For example, simulate one release and reapplication.

```python
from tools.insight_approach.insight_metrics import Sample, score_braking

trace = [Sample(time=i / 50, speed=1.2 - .005 * i, command=-.3,
                brake=i < 5 or i >= 15, request=-.25) for i in range(46)]
activity = score_braking(trace)
assert activity.edges[-1].kind == "reapply"
assert len(activity.edges[-1].response) == 3
```

- An initially active brake has no observed onset. A reapplication requires an observed release. Incomplete gaps and truncated 200 ms response bins are never padded. A short observation can have fewer than three complete bins.
- Each response bin compares the observed acceleration over 200 ms with the request at its start. Positive signed error means insufficient slowing under a negative request. Check the uninterrupted flag and the available clearance samples. These are descriptive outcomes, not an estimate of actuator delay.
- Variation counts changes only between consecutive brake-on samples and assigns them to the ending speed. Near rest is at or below 0.05 m/s. Each uninterrupted run contributes its absolute net change, so monotone buildup contributes zero back-and-forth change. Report the observed duration with rates.
- Score both a fixed reference and the live request separately. Keep historical-time comparisons separate from the events actually present in each simulation. Changing which events occur affects the population of the response bins.

This utility has no hardware or messaging dependencies. It cannot infer hydraulic pressure, regenerative torque, physical hold or driver intent.

## Stop confirmation and tracking

Use `pauses` on the full nonnegative speed trace. Each event records a half-open index range and censoring at both trace boundaries. Check the original end and the lead motion change separately. A visit strictly below 0.05 m/s for 51 consecutive samples spans one second. Shorter visits still matter. For command variation only, the exact boundary of 0.05 m/s belongs to the near-rest bucket.

```python
from tools.insight_approach.maneuvers import pauses

event, = pauses([.5] * 20 + [.01] * 60 + [.3] * 10)
assert event.crosses(25) and event.confirmed
assert not event.confirmed_before(25)
```

Pass five aligned arrays to `compare_tracking(recorded, planner, model, reference, candidate)`. Supply recorded speed, recorded planner and model accelerations, then the two simulated speed traces. Slice off any synthetic continuation first. Use the same speed channel for both runs. Historical comparisons can use indicated speed while motion checks use body speed. The API assumes a continuous 50 Hz grid. Validate time deltas and split at gaps before use.

The fixed comparison uses recorded speed above 0.05 m/s and below the chosen limit, recorded planner demand below −0.02 m/s², and recorded speed above 0.05 m/s at the response end. The default limit is 4 mph. Use `limit=MPH` for the last mph. The two moving cohorts instead use each run's speed with those criteria. The matched cohort starts from the fixed set and requires both ending speeds at least 0.05 m/s and starting speeds within the supplied tolerance. The default tolerance is 0.05 m/s.

Keep the returned sample counts and missing scores. The moving cohorts can contain different cases. The fixed means retain errors when a simulation stops early. Report confirmed stops, missed holds and minimum clearance separately from tracking.
