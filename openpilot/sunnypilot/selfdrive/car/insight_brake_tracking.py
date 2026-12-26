"""Causal, log-only estimates. No controller interface or actuator units."""
import math
from collections import Counter, defaultdict, deque
from statistics import median

from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import MPH, SPEED, Model, Sample, weights

WINDOW = .30
LAG = .26  # Midpoint of the existing 0.16-0.36 s raw-speed label.
RISE = .20 * MPH  # Exploratory roll marker, never a brake threshold.


class Tracking:
  """Separate short-lived tracking error from persistent, event-weighted observations."""
  def __init__(self, model: Model, report):
    self.model = model
    self.report = report
    self.counts: Counter[str] = Counter()
    self.pending: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=128))
    self.history: deque[Sample] = deque(maxlen=128)
    self.last_vote = self.last_report = -math.inf
    self.reset()

  def reset(self):
    self.history.clear()
    self.last_brake = self.onset = -math.inf
    self.mode = ""
    self.rolling = False
    self.bias = 0.
    self.last_update = -math.inf

  def _vote(self, key, value, t):
    values = self.pending[key]
    if key.startswith("stop_") and values:
      values[0] = max(values[0], value)
    else:
      values.append(value)
    self.last_vote = t

  def commit(self):
    if not self.pending:
      return False
    for key, values in self.pending.items():
      # At most one vote per context in an event, including uneventful holds.
      self.model.update_context(key, median(values))
    self.pending.clear()
    self.counts["events"] += 1
    return True

  def _delay(self, s):
    # First additional slowing after a brake edge. This is a measured response
    # proxy, not an isolated actuator delay. A timeout is not a zero-delay vote.
    prev = self.history[-1] if self.history else None
    if not s.br or s.gas != -30000 or s.plan >= 0. or s.cmd >= 0. or s.v < MPH or abs(s.pitch) > .025:
      self.onset = -math.inf
    elif prev is not None and not prev.br:
      before = [p for p in self.history if s.t - p.t <= .20]
      if before and s.t - before[0].t >= .14 and all(not p.br and p.gas == -30000 and abs(p.pitch - s.pitch) < .006 for p in before):
        self.onset = s.t
        self.edge = s
        self.delay_key = "delay_reapply" if s.t - self.last_brake <= 1. else "delay_onset"
        self.before = (s.raw - before[0].raw) / (s.t - before[0].t)
    if s.br:
      self.last_brake = s.t
    if self.onset == -math.inf:
      return
    elapsed = s.t - self.onset
    if elapsed > .80 or abs(s.pitch - self.edge.pitch) > .006:
      self.counts["delay_unresolved"] += 1
      self.onset = -math.inf
    elif elapsed >= .10:
      raw = (s.raw - self.edge.raw) / elapsed
      filtered = (s.v - self.edge.v) / elapsed
      if max(raw, filtered) < min(-.1, self.before - .15) and abs(raw - filtered) <= .50:
        self._vote(self.delay_key, elapsed, s.t)
        self.onset = -math.inf

  def observe(self, s: Sample):
    if not (s.active and s.monitor_valid and s.st != s.rel
            and all(map(math.isfinite, (s.t, s.v, s.raw, s.a, s.pitch, s.cmd, s.cc, s.plan, s.model_accel, s.projected)))
            and -.10 <= s.v < 2.65 and 0. <= s.raw < 2.65 and abs(s.v - s.raw) < .28 and abs(s.pitch) < .10):
      if self.history:
        self.reset()
      return
    if self.history and not .005 <= s.t - self.history[-1].t <= .045:
      self.reset()
    self.counts["frames"] += 1
    self._delay(s)
    # Stop flags can agree while the instantaneous acceleration is slightly positive.
    # The velocity forecast is context only. Never let it assert stop intent.
    stopping = s.st and s.stop and s.model_stop
    moving = s.pid and s.rel and not s.stop and not s.model_stop and max(s.plan, s.model_accel, s.cc) < 0.
    mode = ("stop" if stopping else "moving" if moving else "") + ("_on" if s.br else "_off")
    if mode != self.mode:
      self.mode, self.since = mode, s.t
      self.bias = 0.
      self.rolling = False
      self.last_update = -math.inf
    self.history.append(s)
    horizon = WINDOW if stopping else WINDOW + LAG
    if not (stopping or moving) or s.t - self.since < horizon - .005:
      return
    if not stopping and s.t - self.last_update < .095:
      return
    start = min(self.history, key=lambda p: abs(p.t - (s.t - WINDOW)))
    dt = s.t - start.t
    if abs(dt - WINDOW) > .025 or start.t < self.since:
      return
    dv, raw_dv = s.v - start.v, s.raw - start.raw
    if abs(dv - raw_dv) / dt > .75:
      self.counts["disagreement"] += 1
      return

    if stopping:
      if max(s.v, s.raw, start.v, start.raw) > MPH:
        return
      roll = min(dv, raw_dv) >= RISE
      self._vote(mode, float(roll), s.t)
      if not roll or self.rolling:
        return
      self.rolling = True
      self.counts["rolls"] += 1
      # Only the confirmed increase is identifiable here. Do not integrate
      # through standstill or infer brake effectiveness from a disabled brake.
      self._log(s, "roll", min(dv, raw_dv), dt, 0.)
      return

    # Integrate the earlier planner request over the observed speed interval.
    # Use the midpoint label delay from #28, never a future measurement.
    request = [p for p in self.history if start.t - LAG - .01 <= p.t <= s.t - LAG + .01 and p.t >= self.since]
    if len(request) < 2 or request[-1].t - request[0].t < dt - .045:
      return
    target = sum(p.plan for p in request) / len(request)
    delta = (dv + raw_dv) / 2 - max(-start.v, dt * target)
    error = delta / dt
    if abs(error) > 4. or min(s.raw, s.v, start.raw, start.v) < .5 * MPH:
      self.bias = 0.
      return
    # A bounded fading estimate of *physical* shortfall. Never integrate
    # proposed corrections or feed hypothetical commands back as observations.
    elapsed = s.t - self.last_update
    self.last_update = s.t
    if elapsed > .2:
      self.bias = 0.
    alpha = 1. - math.exp(-min(elapsed, .10) / .30)
    self.bias += alpha * (max(-1., min(1., error)) - self.bias)
    self.counts["windows"] += 1
    if not s.br and abs(error) <= 1. and (s.gas == -30000 or -128 <= s.gas <= 0):
      window = [p for p in self.history if p.t >= request[0].t]
      coast = s.gas == -30000
      if all((p.gas == -30000 if coast else -128 <= p.gas <= 0) and abs(p.pitch) <= .025 and
             abs(p.pitch - s.pitch) < .006 and abs(p.cmd - s.cmd) <= .25 for p in window):
        index = max(weights(SPEED, start.v), key=lambda pair: pair[1])[0]
        self._vote(f"coast_{index}" if coast else f"offset_{index}", error, s.t)
    if s.t - self.last_report >= .25:
      self._log(s, "tracking", delta, dt, target)

  def _log(self, s, kind, delta, dt, target):
    self.last_report = s.t
    observed = delta / dt
    fade = min(1., (2.65 - s.v) / .60)
    estimate = observed if kind == "roll" else self.bias * fade
    # Compare the short-term estimate to prior events, without mixing them
    # into this event's labels. A roll frequency is not an acceleration.
    prior = None
    events = drives = 0
    if kind == "tracking" and s.br and s.gas == -30000 and .20 <= -s.cmd <= 2.:
      pred = self.model.predict(s.v, s.cmd)
      prior, events, drives = pred.predicted - s.plan, pred.events, pred.drives
    elif kind == "tracking" and not s.br and (s.gas == -30000 or -128 <= s.gas <= 0):
      index = max(weights(SPEED, s.v), key=lambda pair: pair[1])[0]
      rows = self.model.context.get(f"coast_{index}" if s.gas == -30000 else f"offset_{index}", [])
      if rows:
        prior, events, drives = median(x for _, x in rows), len(rows), len({n for n, _ in rows})
    self.report(kind, s.t, mode=self.mode, speed=s.v, raw=s.raw, projected=s.projected, model=s.model_accel,
                plan=s.plan, request=s.cc, command=s.cmd, gas=s.gas, brake=s.br, standstill=s.st,
                stop=s.stop, model_stop=s.model_stop, pitch=s.pitch, interval=dt, target=target,
                prior=prior, prior_events=events, prior_drives=drives,
                delta_v=delta, error=observed, estimate=estimate, correction=-min(1., max(0., estimate)))
