"""Moving, one-sided residual correction for the signed-offset Insight."""
from collections import deque
from collections.abc import Callable

from opendbc.car.honda.insight_stop import MAX_SPEED as ONE_MPH
from opendbc.car.honda.insight_stop import StopIntent


UNWIND_STEP = .018  # m/s² per 50 Hz send


class AdaptiveBrake:
  def __init__(self):
    self.prior: Callable[[float, float], float] | None = None
    self.history: deque[tuple[int, float, float, float]] = deque(maxlen=24)
    self.reset()

  def reset(self):
    self.last_ns = 0
    self.history.clear()
    self.trim = self.feed = self.integral = self.shortfall = self.carry = 0.

  def observe(self, now_ns: int, intent: StopIntent | None, moving: bool, accel: float, stopping: bool = False):
    # Check withdrawals at 100 Hz, even between 50 Hz ACC packets.
    if intent is None or not (now_ns > 0 and accel < 0. and intent.plan < 0. and intent.model < 0.):
      self.reset()
      return
    if self.last_ns and not 0 < now_ns - self.last_ns <= 50_000_000:
      self.reset()
    if not moving:
      # Preserve only live feedback across the PID → stopping edge, including
      # when it falls between sends. Discard history and the prior immediately.
      carry = max(self.carry, self.trim - self.feed) if stopping and intent.confirmed and intent.slowing else 0.
      self.reset()
      if carry > 0.:
        self.carry = min(.30, carry)
        self.last_ns = now_ns
      return

    self.carry = 0.
    self.last_ns = now_ns
    self.plan = intent.plan
    self.confirmed = intent.confirmed

  def update(self, v: float, raw: float, pitch: float, command: float, creep: float, braking: bool,
             previous: float = 0., recovery: float = 0.) -> float:
    if not self.last_ns or not -3.5 < command < 0. or not (0. < min(v, raw) <= max(v, raw) < 2.65):
      self.reset()
      return 0.

    if self.carry > 0.:
      # Only soften a release. Keep the stronger of recovery and carry,
      # stay inside the shared budget and unwind even if braking persists.
      used = max(0., min(command - previous, self.carry - recovery, .30 - creep)) if braking else 0.
      self.carry = max(0., used - UNWIND_STEP)
      return used

    # Keep #27 and both moving corrections inside one budget. Leave the
    # native stopping ramp and the hold controller in charge at rest.
    fade = min(1., (2.65 - max(v, raw)) / .60, max(0., (min(v, raw) - .05) / .20))
    budget = max(0., min(.50 - creep, 3.5 + command, .50 * fade))
    desired = 0.
    # Historical brake loss is relative to a fixed curve. It is not necessarily
    # a remaining error after PID and the native low-speed correction. Only
    # accelerate recovery up to the shortfall confirmed on the previous send.
    if (self.prior is not None and self.shortfall > 0. and braking and not self.confirmed
        and min(v, raw) >= ONE_MPH and abs(pitch) <= .025 and -2. <= command <= -.2):
      desired = min(self.shortfall, self.prior(v, command))
    self.feed += max(-.012, min(.009, desired - self.feed))
    self.feed = min(self.feed, budget)

    # The 200 ms measurement interval trails the demand interval by 260 ms.
    # Ignore a noisy slope or a window with irregular packet timing.
    self.shortfall = 0.
    self.history.append((self.last_ns, v, raw, self.plan))
    if len(self.history) == 24:
      start, v0, raw0, _ = self.history[-11]
      elapsed = (self.last_ns - start) * 1e-9
      dv, dr = v - v0, raw - raw0
      if (.17 <= elapsed <= .23 and 430_000_000 <= self.last_ns - self.history[0][0] <= 490_000_000
          and abs(dv - dr) < .09):
        target = sum(self.history[i][3] for i in range(10)) / 10.
        error = (.5 * (dv + dr) - max(-.5 * (v0 + raw0), target * elapsed)) / elapsed
        if error > .055:
          self.shortfall = error - .055
          self.integral += .02 * min(.50, 1.3 * self.shortfall)
        elif error < -.055:
          self.integral -= .02 * min(.80, 1.7 * (-error - .055))

    # Feedback can cancel the prior, but never weaken the underlying command.
    self.integral = max(-self.feed, min(self.integral, budget - self.feed))
    self.trim = min(budget, max(self.trim - UNWIND_STEP, min(self.trim + .010, self.feed + self.integral)))
    self.integral = min(self.integral, self.trim - self.feed)
    return self.trim
