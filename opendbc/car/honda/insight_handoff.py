"""Brake integral transfer after a held stop on a signed-offset Insight."""
import math

from opendbc.car.honda.insight_stop import MAX_SPEED, StopIntent
from opendbc.car.honda.nidec_long_helpers import update_insight_braking


class BrakeHandoff:
  def __init__(self):
    self.reset()

  def reset(self):
    self.last_ns = 0
    self.last_hold = self.last_launch = self.last_release = -1000
    self.rate = self.delta_v = 0.
    self.sends = 0
    self.returning = False

  def observe(self, frame: int, now_ns: int, valid: bool, intent: StopIntent | None, speed: float, raw: float,
              accel: float, pid: bool, held: bool) -> bool:
    """Sample every 10 ms. Return whether both targets have canceled a stale launch request."""
    if (not valid or intent is None or not math.isfinite(accel) or now_ns <= 0 or not -.10 <= speed < MAX_SPEED
        or not abs(raw) < MAX_SPEED or abs(speed - raw) >= .28):
      self.reset()
      return False
    if self.last_ns and not 0 < now_ns - self.last_ns <= 50_000_000:
      self.reset()
    self.last_ns = now_ns

    if held and abs(raw) <= .044704 and abs(speed) <= .15:
      self.last_hold = frame
    pending = frame - self.last_hold <= 130  # 1.3 s from the last near-rest hold
    launch = pending and pid and intent.departing and accel >= .001
    if launch:
      self.last_launch = frame
    self.rate = min(intent.plan, accel) if launch and min(intent.plan, accel) > .10 else 0.
    if not self.rate:
      self.sends = 0
      self.delta_v = 0.

    stop = pending and intent.confirmed and intent.slowing
    self.returning = stop and frame - self.last_launch <= 30
    return stop and pid and accel > 0.

  def release(self, frame: int, integral: float, accel: float, previous: float, braking: bool,
              held: bool, retain: bool, hill: float, wind: float, alpha: float) -> tuple[float, float]:
    """Return applied and stored integral at 50 Hz. Keep native unwind until launch is confirmed."""
    native = min(0., integral + .02)
    continued = self.last_release == frame - 2
    if not self.rate or retain or not (held or continued):
      return native, native
    if held and not update_insight_braking(True, accel + native + hill + wind + alpha, True):
      # The normal unwind already releases the brake on this send.
      self.last_release = -1000
      return native, native

    self.last_release = frame
    self.sends = (self.sends if continued else 0) + 1
    self.delta_v = (self.delta_v if continued else 0.) + .02 * self.rate
    confirmed = self.sends >= 5 and self.delta_v >= .044704  # 0.1 mph of requested speed gain
    step = .08 if confirmed else .02
    goal = min(0., integral + step)
    if braking and previous < 0.:
      # Track the applied output even when the stop ramp concealed a deeper integral.
      goal = max(goal, min(0., previous - accel + (step if confirmed else 0.)))
      goal = min(goal, previous - accel + .11)
    applied = max(-1.98, min(0., goal))  # -2.0 integral limit after one native release step
    return applied, applied if confirmed else native
