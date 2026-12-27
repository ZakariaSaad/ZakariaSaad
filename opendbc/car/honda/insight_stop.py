"""Low-speed brake acquisition and release for the signed-offset Honda Insight."""
import math
from typing import NamedTuple

from opendbc.car.honda.nidec_long_helpers import INSIGHT_BRAKE_FORCE_ON, INSIGHT_BRAKE_FORCE_RELEASE

MAX_SPEED = 0.44704  # 1 mph
RECOVERY_STEP = 0.08  # m/s^2 per 50 Hz send
ARM_NS = 120_000_000
BRIDGE_NS = 160_000_000
DECEL_NS = 1_800_000_000


class StopIntent(NamedTuple):
  confirmed: bool
  quiet: bool
  slowing: bool
  forecast: float
  plan: float
  model: float
  departing: bool = False


def classify(plan, model, plan_stop, model_stop, forecast):
  return classify_motion(plan, model, plan_stop, model_stop, forecast) if max(plan, model) < .10 else None


def classify_motion(plan, model, plan_stop, model_stop, forecast):
  if not math.isfinite(plan) or not math.isfinite(model):
    return None
  # Missing projections cannot authorize retention, even at zero measured speed.
  speed = abs(forecast) if forecast is not None and math.isfinite(forecast) else math.inf
  return StopIntent(plan_stop and model_stop, max(plan, model) < 0.05 and speed < 0.05,
                    max(plan, model) < -0.01, speed, plan, model,
                    not plan_stop and not model_stop and min(plan, model) > 0.)


def stop_intent(sm, controls, now_ns):
  for source, name in ((sm, "modelV2"), (sm, "longitudinalPlan"), (controls, "carControl")):
    stamp = source.logMonoTime[name]
    if not (source.valid[name] and source.alive[name] and 0 < stamp <= now_ns and now_ns - stamp <= 150_000_000):
      return None
  plan, model = sm["longitudinalPlan"], sm["modelV2"]
  if not 0 < plan.modelMonoTime <= now_ns or now_ns - plan.modelMonoTime > 150_000_000:
    return None
  velocity = model.velocity
  forecast = velocity.x[14] if len(velocity.x) > 14 and len(velocity.t) > 14 and abs(velocity.t[14] - 1.914) < 0.01 else None
  return classify_motion(plan.aTarget, model.action.desiredAcceleration, plan.shouldStop, model.action.shouldStop, forecast)


class StopResponse:
  def __init__(self):
    self.reset()

  def reset(self):
    self.last_ns = self.start_ns = self.confirmed_ns = 0
    self.previous = 0.
    self.acquire = self.retain = self.decelerating = False

  def observe(self, now_ns, intent, valid, speed, raw, accel, stopping, braking):
    # Check at 100 Hz, including the ticks between ACC sends.
    if self.last_ns and not 0 < now_ns - self.last_ns <= 50_000_000:
      self.reset()
    if (not valid or intent is None or max(intent.plan, intent.model) >= .10
        or not (-0.10 <= speed < MAX_SPEED and 0. <= raw < MAX_SPEED)
        or abs(speed - raw) >= 0.28 or not math.isfinite(accel) or now_ns <= 0):
      self.reset()
      return

    self.last_ns = now_ns
    self.acquire = intent.confirmed and stopping and accel < 0.
    if self.acquire and braking:
      # A momentary return of the stop flags cannot renew a previous timeout.
      self.start_ns = now_ns if self.retain or not self.start_ns else self.start_ns
      self.confirmed_ns = now_ns
      self.retain = self.decelerating = False
      return

    armed = self.confirmed_ns > 0 and self.confirmed_ns - self.start_ns >= ARM_NS
    # The stop votes can return one send before PID switches to stopping.
    # Keep an existing bridge under the same deadline, without rearming it.
    returning = self.retain and intent.slowing and accel < 0.
    if (not intent.confirmed or returning) and armed and braking and self.previous < 0.:
      age = now_ns - self.confirmed_ns
      # A near-zero prediction permits a short gap in the flags. Longer gaps
      # require continuous negative targets and both speed signals at rest.
      # Hysteresis applies only after entering on a low forecast.
      quiet = age <= BRIDGE_NS and intent.quiet and accel < 0.05
      slowing = (age <= DECEL_NS and intent.slowing and accel <= 0. and max(abs(speed), raw) < 0.05
                 and intent.forecast < (1.20 if self.decelerating else 0.60))
      self.decelerating = slowing and (not self.retain or self.decelerating)
      self.retain = quiet or self.decelerating
      if self.retain:
        return
    self.start_ns = self.confirmed_ns = 0
    self.retain = self.decelerating = False

  def apply(self, command, offset, requested=0.):
    if not self.last_ns:
      return command
    if not math.isfinite(command) or not math.isfinite(offset):
      self.reset()
      return command

    if self.acquire and -3.5 <= command <= 0.:
      # Clear the engagement threshold by 0.02. Allow the floor past 1.0
      # only to the extent already requested before the stopping limiter.
      bound = max(-1.10, min(-1., requested))
      floor = max(bound, min(-0.60, INSIGHT_BRAKE_FORCE_ON - offset - 0.02))
      command = min(command, max(floor, self.previous - RECOVERY_STEP))
    elif self.retain:
      # A gap can only preserve braking, never acquire it or build extra effort.
      held = min(command, max(-1., self.previous))
      if held + offset > INSIGHT_BRAKE_FORCE_RELEASE:
        self.reset()
        return command
      command = held
    self.previous = min(0., command)
    return command
