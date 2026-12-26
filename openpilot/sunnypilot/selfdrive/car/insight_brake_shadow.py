"""Passive Insight brake observations. SI units. No control or messaging dependencies."""
import math
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from statistics import median, pstdev
from typing import NamedTuple

MPH = 0.44704
# Centers for interpolation. Below 0.5 mph raw speed is too ambiguous for this estimator.
SPEED = tuple(x * MPH for x in (.5, .75, 1., 1.25, 1.5, 2., 3., 4., 5., 6.))
EFFORT = (.2, .4, .6, .8, 1., 1.3, 1.6, 2.)
# Frozen hypothesis from the #25 response study. Never read or modify controller state.
KNOTS = (.33, .60, .83, 1.23, 1.55, 2.05, 2.65)
LOSS = (.62, .42, .22, .19, .16, .09, .06)
MEMORY = 32  # independent event medians per cell
MAX_AGE = 20  # drives
SCHEMA = 2
CONTEXTS = {"delay_onset", "delay_reapply", "stop_on", "stop_off"} | {f"{mode}_{i}" for mode in ("coast", "offset") for i in range(len(SPEED))}


class Sample(NamedTuple):
  t: float
  v: float
  raw: float
  a: float
  pitch: float
  cc: float
  cmd: float
  gas: int
  br: bool
  st: bool
  rel: bool
  active: bool
  pid: bool
  valid: bool
  plan: float
  stop: bool = False
  model_stop: bool = False
  model_accel: float = math.nan
  projected: float = math.nan
  monitor_valid: bool = False


def weights(grid, value):
  i = bisect_right(grid, value)
  if i == 0 or i == len(grid):
    return ((0 if i == 0 else i - 1, 1.),)
  w = (value - grid[i-1]) / (grid[i] - grid[i-1])
  return ((i-1, 1.-w), (i, w))


def cell(v, effort):
  i = max(weights(SPEED, v), key=lambda p: p[1])[0]
  j = max(weights(EFFORT, effort), key=lambda p: p[1])[0]
  return f"{i},{j}"


@dataclass(frozen=True)
class Prediction:
  baseline: float
  predicted: float
  weight: float
  events: int
  drives: int


class Model:
  """One vote per braking event per cell. Stored values are residuals in m/s²."""
  def __init__(self):
    self.drive = 0
    self.cells: dict[str, list[tuple[int, float]]] = {}
    self.context: dict[str, list[tuple[int, float]]] = {}

  def start_drive(self):
    self.drive += 1
    for table in (self.cells, self.context):
      for key, rows in table.items():
        table[key] = [(n, x) for n, x in rows if self.drive - n < MAX_AGE]

  def update_context(self, key, value):
    self.context[key] = (self.context.get(key, []) + [(self.drive, value)])[-MEMORY:]

  def context_summary(self):
    result = {}
    for key, rows in self.context.items():
      if rows:
        values = [x for _, x in rows]
        result[key] = {"events": len(rows), "drives": len({n for n, _ in rows}), "median": median(values),
                       "mean": sum(values) / len(values), "spread": pstdev(values)}
    return result

  def update(self, key, values):
    # Bound influence without censoring real poor outcomes from the evaluation.
    value = max(-1., min(1., median(values)))
    self.cells[key] = (self.cells.get(key, []) + [(self.drive, value)])[-MEMORY:]

  def predict(self, v, cmd):
    fixed = cmd + sum(w * LOSS[i] for i, w in weights(KNOTS, v))
    fade = min(1., max(0., (2.65 - v) / .60))
    events = drives = 0
    delta = confidence = 0.
    for i, wi in weights(SPEED, v):
      for j, wj in weights(EFFORT, -cmd):
        rows = self.cells.get(f"{i},{j}", [])
        if not rows or wi * wj == 0:
          continue
        values = [x for _, x in rows]
        n, routes = len(values), len({d for d, _ in rows})
        # Report support from the nearest cell, never sum correlated neighbors.
        if f"{i},{j}" == cell(v, -cmd):
          events, drives = n, routes
        age = self.drive - rows[-1][0]
        support = n / (n + 6.) * min(1., routes / 3.) * (1. - age / MAX_AGE)
        w = wi * wj * fade * support / (1. + (pstdev(values) / .20)**2)
        delta += w * median(values)
        confidence += w
    return Prediction(fixed, fixed + delta, confidence, events, drives)

  def dump(self):
    return {"version": SCHEMA, "drive": self.drive, "cells": self.cells, "context": self.context}

  def summary(self, keys=None):
    """Human-readable grid, including uncertainty and the faded prediction at each center."""
    result = {}
    for key, rows in self.cells.items():
      if rows and (keys is None or key in keys):
        i, j = map(int, key.split(","))
        values = [x for _, x in rows]
        result[key] = {"mph": SPEED[i] / MPH, "command": -EFFORT[j], "median_residual": median(values),
                       "spread": pstdev(values), **vars(self.predict(SPEED[i], -EFFORT[j]))}
    return result

  @classmethod
  def load(cls, data):
    model = cls()
    if data['version'] != SCHEMA or type(data['drive']) is not int or not 0 <= data['drive'] < 10**9:
      raise ValueError("invalid brake shadow version or drive")
    model.drive = data['drive']
    grid = {f"{i},{j}" for i in range(len(SPEED)) for j in range(len(EFFORT))}
    for name, allowed, table in (("cells", grid, model.cells), ("context", CONTEXTS, model.context)):
      for key, rows in data[name].items():
        if key not in allowed or len(rows) > MEMORY:
          raise ValueError("invalid cell")
        last = 1
        for n, x in rows:
          if (type(n) is not int or not last <= n <= model.drive or model.drive - n >= MAX_AGE
              or type(x) not in (float, int) or not -1. <= x <= 1.
              or (key.startswith("stop_") and x not in (0., 1.)) or (key.startswith("delay_") and not 0. < x <= .8)):
            raise ValueError("invalid observation")
          table.setdefault(key, []).append((n, float(x)))
          last = n
    return model


class Observer:
  """Causal observer. Predict first, label from delayed raw motion, learn only after the event."""
  def __init__(self, model: Model, emit=None):
    self.model = model
    self.emit = emit
    self.counts: Counter[str] = Counter()
    self.history: deque[Sample] = deque(maxlen=48)
    self.pending: deque[tuple[Sample, Prediction]] = deque()
    self.residuals: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=512))
    self.event = 0
    self.last_t = self.last_brake = self.last_prediction = -math.inf

  def _commit(self):
    if self.residuals:
      for key, values in self.residuals.items():
        self.model.update(key, values)
      self.counts["events"] += 1
      self.residuals.clear()

  def _interrupt(self, reason):
    self.counts[reason] += 1
    self.counts["interrupted"] += len(self.pending)
    self.pending.clear()
    self.history.clear()

  def finish(self):
    self._interrupt("end")
    self._commit()
    self.last_t = self.last_brake = self.last_prediction = -math.inf

  def observe(self, s: Sample):
    self.counts["frames"] += 1
    if not math.isfinite(s.t):
      self._interrupt("clock")
      return
    if not .005 <= s.t - self.last_t <= .045:
      self._interrupt("break")
    self.last_t = s.t
    if s.t - self.last_brake > 1.:
      self._commit()
    if not (s.active and s.valid and s.pid and s.rel and not s.st):
      self._interrupt("unavailable")
      return
    if not all(map(math.isfinite, (s.raw, s.v, s.a, s.cmd, s.pitch, s.cc, s.plan))) or min(s.v, s.raw) <= 0 or abs(s.v - s.raw) >= .28:
      self._interrupt("motion")
      return
    if not s.br or s.gas != -30000 or s.cmd >= 0. or s.cc >= 0. or s.plan >= 0.:
      self._interrupt("coast" if s.gas <= 0 and not s.br else "other")
      return
    if s.t - self.last_brake > 1.:
      self.event += 1
    self.last_brake = s.t
    if abs(s.pitch) > .025 or s.cmd <= -3.49:
      self._interrupt("grade_or_limit")
      return
    self.history.append(s)
    while self.pending and s.t - self.pending[0][0].t >= .38:
      anchor, pred = self.pending.popleft()
      self._score(anchor, pred)

    if s.raw < .5 * MPH:
      self.counts["near_rest"] += 1
    elif s.v >= 2.65:
      self.counts["reference" if s.v <= 8*MPH else "above"] += 1
    elif s.t - self.history[0].t < .30:
      self.counts["onset"] += 1
    elif not (.5 * MPH <= s.v and .20 <= -s.cmd <= 2.):
      self.counts["outside"] += 1
    elif s.t - self.last_prediction >= .095:
      self.last_prediction = s.t
      self.pending.append((s, self.model.predict(s.v, s.cmd)))
      self.counts["predictions"] += 1

  def _score(self, s, pred):
    window = [p for p in self.history if p.t >= s.t - .10]
    if not window or window[0].t > s.t:
      self.counts["timing"] += 1
      return
    if any(abs(p.pitch - s.pitch) > .006 or abs(p.cmd - s.cmd) > .25 for p in window):
      self.counts["transition"] += 1
      return
    start, end, filtered = (min(window, key=lambda p: abs(p.t - s.t - delay)) for delay in (.16, .36, .38))
    if abs(start.t - s.t - .16) > .02 or abs(end.t - s.t - .36) > .02 or abs(filtered.t - s.t - .38) > .02:
      self.counts["timing"] += 1
      return
    measured = (end.raw - start.raw) / (end.t - start.t)
    slope = (end.v - start.v) / (end.t - start.t)
    if abs(measured) > 4. or abs(measured - slope) > .75 or abs(measured - filtered.a) > 1.:
      self.counts["disagreement"] += 1
      return
    key = cell(s.v, -s.cmd)
    if self.emit is not None:
      self.emit({"event": self.event, "cell": key, "time": s.t, "speed": s.v, "pitch": s.pitch, "plan": s.plan, "request": s.cc,
                 "command": s.cmd, **vars(pred), "measured": measured, "filtered": filtered.a, "slope": slope,
                 "tracking_error": measured - s.plan, "prediction_error": measured - pred.predicted})
    self.counts["scored"] += 1
    self.residuals[key].append(measured - pred.baseline)
