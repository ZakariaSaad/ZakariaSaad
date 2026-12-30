"""Trim excess moving brake compensation on an easing Insight approach."""
from collections import deque

from opendbc.car.honda.insight_stop import MAX_SPEED as ONE_MPH
from opendbc.car.honda.insight_stop import StopIntent
from opendbc.car.honda.nidec_long_helpers import INSIGHT_BRAKE_FORCE_ON


def _unit(x: float) -> float:
  return max(0., min(1., x))


class BrakeEasing:
  def __init__(self):
    self.history: deque[tuple[int, float, float, float]] = deque(maxlen=16)
    self.reset()

  def reset(self):
    self.history.clear()
    self.last_ns = 0
    self.request = self.plan = self.trim = self.relief = 0.

  def observe(self, now_ns: int, active: bool, intent: StopIntent | None, request: float):
    # Check authority and changes of intent even between 50 Hz sends.
    if not active or now_ns <= 0 or intent is None or not intent.slowing or not -1.5 < request < 0.:
      self.reset()
      return
    if self.last_ns and (not 0 < now_ns - self.last_ns <= 30_000_000 or request < self.request - .01 or intent.plan < self.plan - .02):
      self.reset()
    self.last_ns, self.request, self.plan = now_ns, request, intent.plan

  def apply(self, speed: float, raw: float, command: float, road_load: float, adaptive: float) -> float:
    previous = self.relief
    self.relief = 0.
    if not self.last_ns:
      return command

    h = self.history
    h.append((self.last_ns, speed, raw, self.request))
    if len(h) < 16 or not ONE_MPH < speed < 2 * ONE_MPH or self.request >= -.30:
      self.trim = 0.
      return command

    # Over 200 ms compare both speed changes with a short average of the
    # earlier request (centered 260 ms ago). Comparing with the current lighter
    # request would misclassify normal actuator lag as excess braking.
    t0, v0, raw0, prior = h[-11]
    dt = (self.last_ns - t0) * 1e-9
    dv, dr = speed - v0, raw - raw0
    if not (.17 <= dt <= .23 and 270_000_000 <= self.last_ns - h[0][0] <= 330_000_000
            and max(dv, dr) < 0. and abs(dv - dr) < .09):
      self.trim = 0.
      return command
    target = sum(h[i][3] for i in range(5)) / 5.
    excess = target - .5 * (dv + dr) / dt
    easing = _unit((self.request - prior - .015) / .10)
    demand = _unit((-self.request - .30) / .15) * _unit((1.5 + self.request) / .30)
    # Do not cancel the learner's response to a recent shortfall. Use the
    # previous send's trim, before updating it with the current command.
    margin = _unit((.08 - adaptive) / .06)
    desired = .18 * margin * easing * demand * _unit((excess - .015) / .14)
    self.trim += max(-.020, min(.018, (desired - self.trim) / 3.))

    # Remove only supplemental brake effort. Leave room for the latch even
    # uphill and fade to the original map on both sides of the band.
    weight = min(1., (speed - ONE_MPH) / .22, (2 * ONE_MPH - speed) / .13)
    limit = min(self.request, self.plan, INSIGHT_BRAKE_FORCE_ON - road_load)
    # The rising edge of the speed blend can amplify the internal slew.
    # Bound actual relief too, with no rate limit on restoring needed brake.
    self.relief = min(previous + .018, self.trim * weight, max(0., limit - command))
    # A correction smaller than half a 0.01 m/s² ACCEL count can still
    # change rounding and perturb a later crawl or stop.
    if self.relief < .005:
      self.relief = 0.
    return command + self.relief
