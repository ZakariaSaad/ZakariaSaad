"""Bounded output correction for the Insight's 50 Hz Bosch brake request."""
import math
from collections import deque

from opendbc.car import DT_CTRL, structs
from opendbc.car.honda.values import CarControllerParams

LongCtrlState = structs.CarControl.Actuators.LongControlState
MAX_SPEED = 1.45  # m/s, inside the observed onset of weaker braking
MAX_CORRECTION = 0.08  # m/s²
MAX_INTEGRAL = 2.0  # shared with the original brake integrator
STOP_STEP = 0.002  # existing stopping ramp per packet


def smoothstep(x):
  x = max(0., min(1., x))
  return x * x * (3. - 2. * x)


class InsightBrake:
  """Only shape an established brake request. No control over gas, brake enable, stop or release."""

  def __init__(self, delay):
    # Include the current packet and a full actuator delay (14 samples at 250 ms).
    self.history = deque(maxlen=1 + math.ceil(delay / (2 * DT_CTRL)))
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
      deficit = state.aEgo - actuators.accel - .025
      self.extra = max(0., min(self.extra - STOP_STEP, base - previous, deficit))
      self.output = base - self.extra
      return self.output

    request = actuators.accel
    self.history.append((request, state.aEgo - request))
    low, high = sorted((state.vEgo, state.vEgoRaw))
    self.extra = self._correction(request, base, state.aEgo, low, high)
    command = base - self.extra
    # Dampen a one-count reversal without taking anything out of
    # the requested effort. Only the existing integral can be trimmed.
    weight = smoothstep(min((MAX_SPEED - high) / (MAX_SPEED - 1.), (low - .30) / .30))
    trim = min(.01 * weight, max(0., previous - command), max(0., request - base)) if len(self.history) > 1 else 0.
    self.output = command + trim
    return self.output

  def _correction(self, request, base, measured, low, high):
    if high >= .80 or len(self.history) < self.history.maxlen:
      return 0.
    # Require a persistent deficit even against the mildest recent demand.
    # A rising request alone must not be mistaken for poor brake response.
    requests, errors = zip(*self.history, strict=True)
    deficit = min(min(errors), measured - max(requests)) - .025
    integral = request - base
    weight = smoothstep(min((.80 - high) / .30, (low - .18) / .12))
    # At most 20% of the request and half the existing integral. Both
    # contributions share its original saturation limit. At 50 Hz the
    # additional correction can build at most 0.15 m/s² per second.
    budget = min(MAX_CORRECTION, -.2 * request, .5 * integral, MAX_INTEGRAL - integral,
                 base - CarControllerParams.BOSCH_ACCEL_MIN, .5 * deficit)
    return max(0., min(self.extra + .003, weight * budget))
