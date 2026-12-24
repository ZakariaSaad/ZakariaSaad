"""Low-speed tracking for already active Insight Bosch braking at 50 Hz."""
import math
from collections import deque

from opendbc.car import DT_CTRL, structs
from opendbc.car.honda.values import CarControllerParams

LongCtrlState = structs.CarControl.Actuators.LongControlState
MAX_SPEED = 1.70  # m/s, just inside the measured onset of weaker response
MAX_CORRECTION = 0.15  # m/s²
MAX_INTEGRAL = 2.0  # shared with the original brake integrator
STOP_STEP = 0.002  # existing stopping ramp per packet
SETTLE_PACKETS = 30  # 600 ms after entry or reapplication, including the delayed rebound
MARGIN = 0.025  # m/s²


def smoothstep(x):
  x = max(0., min(1., x))
  return x * x * (3. - 2. * x)


class InsightBrake:
  """Only shape an established brake request. No control over gas, brake enable, stop or release."""

  def __init__(self, delay):
    # Include the current packet and a full actuator delay (14 samples at 250 ms).
    self.window = 1 + math.ceil(delay / (2 * DT_CTRL))
    self.history = deque(maxlen=max(self.window, SETTLE_PACKETS + 1))
    self.reset()

  def reset(self):
    self.history.clear()
    self.extra = 0.
    self.output = None
    self.frame = -3

  @staticmethod
  def eligible(state, actuators, orientation, authority, transmission_kph):
    pid = actuators.longControlState == LongCtrlState.pid and -1.5 <= actuators.accel < -.1 and min(state.vEgo, state.vEgoRaw) > .18
    stopping = actuators.longControlState == LongCtrlState.stopping and actuators.accel < 0.
    return ((pid or stopping) and authority and state.canValid and not state.canTimeout and not state.standstill
            and 0. < transmission_kph < MAX_SPEED * 3.6 and not state.gasPressed and not state.brakePressed
            and not state.regenBraking and not state.stockAeb and not state.brakeHoldActive and not state.parkingBrake
            and not state.espActive and not state.espDisabled and not state.accFaulted and math.isfinite(state.aEgo)
            and math.isfinite(actuators.accel) and len(orientation) == 3 and abs(orientation[1]) < .04
            and 0. < state.vEgo < MAX_SPEED and 0. < state.vEgoRaw < MAX_SPEED and abs(state.vEgo - state.vEgoRaw) < .15)

  def update(self, frame, state, actuators, base, allowed):
    if not allowed or not CarControllerParams.BOSCH_ACCEL_MIN < base < 0.:
      self.reset()
      return base

    if frame != self.frame + 2:
      self.reset()
    self.frame = frame
    # Match CANPacker rounding, including negative half steps.
    previous = math.floor(self.output / .01 + .5) * .01 if self.output is not None else base
    if actuators.longControlState == LongCtrlState.stopping:
      # Never add new effort in stopping. Let the original ramp catch up
      # to the last transmitted command, decaying the offset every packet.
      self.history.clear()
      deficit = state.aEgo - actuators.accel - MARGIN
      fade = smoothstep((min(state.vEgo, state.vEgoRaw) - .16) / .11)
      self.extra = max(0., min(self.extra - STOP_STEP, base - previous, deficit, MAX_CORRECTION * fade))
      self.output = base - self.extra
      return self.output

    request = actuators.accel
    self.history.append((request, state.aEgo - request))
    low, high = sorted((state.vEgo, state.vEgoRaw))
    self.extra = self._correction(request, base, state.aEgo, low, high)
    command = base - self.extra
    # One-sided hysteresis. On a strengthening step only, trim a small
    # part of existing integral effort. Never oppose a request to ease off.
    weight = smoothstep(min((MAX_SPEED - high) / (MAX_SPEED - 1.), (low - .30) / .30))
    trim = min(.02 * weight, max(0., previous - command), max(0., request - base)) if len(self.history) > 1 else 0.
    self.output = command + trim
    return self.output

  def _correction(self, request, base, measured, low, high):
    if len(self.history) < self.history.maxlen:
      return 0.

    # Require a deficit through the actuator delay, including against the
    # mildest recent request. A new increase in demand alone cannot qualify.
    recent = list(self.history)[-self.window:]
    demand = -max(req for req, _ in recent)
    deficit = measured + demand - MARGIN
    integral = request - base
    goal = .5 * integral if deficit > 0. and all(error > 0. for _, error in recent) else 0.

    # Shape the contribution of the existing integral at the output. Changing
    # its stored value would also move the brake latch and gas learning gates.
    step = max(-.004, min(.003, .12 * (goal - self.extra)))
    weight = smoothstep(min((MAX_SPEED - high) / .45, (low - .18) / .12))
    # Reduce headroom if raw and filtered speeds disagree. Convert the
    # disagreement beyond 1 cm/s into an acceleration over a 200 ms window.
    headroom = deficit - max(0., high - low - .01) / .20
    # Very mild requests include rolling and lead restarts. Limit these to
    # 15% of the mildest recent demand, then blend in the full budget.
    allowance = .15 * demand + MAX_CORRECTION * smoothstep((demand - .25) / .35)
    budget = min(MAX_CORRECTION, -.40 * request, headroom, allowance, MAX_INTEGRAL - integral,
                 base - CarControllerParams.BOSCH_ACCEL_MIN)
    # Limits take precedence over slew on release. No second accumulator.
    return max(0., min(self.extra + step, weight * budget))
