"""Insight low-speed longitudinal control at the 50 Hz ACC command rate."""

from bisect import bisect_right
from collections import deque
from math import isfinite

# Fitted during continuous braking. Speed (m/s), gain, bias (m/s²), grade gain,
# transient gain on the change in commanded deceleration over 200 ms.
_RESPONSE = (
  (0.35, 0.5190817, -0.1880147, 0.1517286, 0.5919804),
  (0.50, 0.5336313, -0.1736862, 0.1612118, 0.5586578),
  (0.70, 0.5990429, -0.1215531, 0.1254000, 0.5139429),
  (0.90, 0.7503002, -0.0642233, 0.1168270, 0.6622329),
  (1.10, 0.8224962, -0.0473717, 0.1215558, 0.8877475),
  (1.40, 0.8614451, -0.0479748, 0.1082984, 0.8857307),
  (1.80, 0.9301317, -0.0464382, 0.1031131, 0.7923223),
  (2.30, 0.9663589, -0.0372878, 0.1113839, 0.6774766),
  (2.90, 0.9619372, -0.0152868, 0.0928572, 0.7526515),
  (3.40, 0.9527238, -0.0009987, 0.0778040, 0.7870688),
)
_SPEEDS = tuple(row[0] for row in _RESPONSE)
_DELAY = 19  # 380 ms between demand and observed response
_DEADBAND = 0.018


def _clip(x: float, low: float, high: float) -> float:
  return max(low, min(high, x))


def _smooth(x: float) -> float:
  x = _clip(x, 0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


def _response(speed: float):
  i = max(1, min(len(_SPEEDS) - 1, bisect_right(_SPEEDS, speed)))
  left, right = _RESPONSE[i - 1], _RESPONSE[i]
  fraction = _clip((speed - left[0]) / (right[0] - left[0]), 0.0, 1.0)
  return tuple(x + fraction * (y - x) for x, y in zip(left[1:], right[1:], strict=True))


class InsightApproach:
  """Track moving deceleration separately from final stopping and stationary hold.

  Caller owns vehicle eligibility, driver overrides, authority and CAN limits.
  Speeds are m/s, pitch is radians, and internal slowing and effort are positive.
  """

  def __init__(self, last: float, latch: bool):
    self.prev = max(0.0, -last) if latch else 0.0
    self.continuous = self.prev
    self.on = 50 if latch else 0
    self.off = 0 if latch else 50
    self.reapply_gain = 1.0
    self.coast_error = 0.0
    self.stop_ticks = 0
    self.entry_effort = 0.0
    self.settled = False
    self._reset_tracking(self.prev)

  def _reset_tracking(self, effort: float) -> None:
    self.shortfall = self.residual = self.demand_rate = 0.0
    self.last_demand: float | None = None
    self.history: deque[tuple[float, float | None]] = deque([(effort, None)] * _DELAY, maxlen=_DELAY)

  def _stop(self, demand: float, speed: float, slowing: float, raw: float, equilibrium: float, plan: float | None) -> float:
    if not self.stop_ticks:
      self.entry_effort = self.prev
      self._reset_tracking(0.0)
      self.settled = False
    self.stop_ticks += 1
    # The live plan sets the moving floor. LongControl's hold ramp can continue after rest.
    floor = max(0.0, -plan) if plan is not None else demand
    self.settled = self.settled or (raw < 0.05 and speed < 0.08)
    if self.settled:
      return min(max(demand, self.prev, 0.95), self.prev + 0.028)

    # Ease off as the speed estimate drops from 0.225 to 0.155 m/s.
    blend = _smooth((0.225 - speed) / 0.070)
    bridge = _clip(self.entry_effort, 0.87, 1.05)
    target = max((1.0 - blend) * bridge + blend * 0.38, floor, equilibrium + 0.05)
    if self.stop_ticks > 24 and slowing < 0.12:
      target = max(target, self.prev + 0.010)
    if self.stop_ticks > 70:
      target = max(demand, target)
    return max(floor, _clip(target, max(0.0, self.prev - 0.034), self.prev + 0.018))

  def _select_brake(self, demand: float, speed: float, slowing: float, equilibrium: float, prior_brake: bool) -> bool:
    excess = demand - equilibrium
    if prior_brake:
      # Keep a deficit-triggered application while the measured shortfall is
      # present. Entry and release used to disagree on the very next packet.
      if demand > 0.12 and demand - slowing > 0.04 and self.demand_rate > -0.25:
        return True
      return (excess > -0.11 or (demand > 0.16 and speed < 1.55 and slowing < demand + 0.22) or
              (self.prev > equilibrium and demand > 0.13 and slowing < demand + 0.04))

    # Discount the first 200 ms after release while prior braking can still affect speed.
    if demand < equilibrium + 0.1 and self.off < 10:
      self.shortfall = min(self.shortfall, 0.05)
    error = _clip(demand - slowing, -0.7, 0.7)
    self.shortfall = _clip(self.shortfall * 0.986 + 0.02 * error * _smooth(self.off / 10.0), 0.0, 0.5)
    return excess + self.shortfall > 0.10 or (demand > 0.17 and speed < 1.55 and self.shortfall > 0.055 and demand - slowing > 0.08)

  def _moving_effort(self, demand: float, speed: float, slowing: float, pitch: float, prior_brake: bool, gap: float, lead: float) -> float:
    if not prior_brake:
      self.on = 0
      self.prev = demand
      self.residual = 0.0
      self.reapply_gain = 0.4 if self.off < 25 else 1.0
    self.on += 1
    self.off = 0
    self.shortfall = 0.0
    delayed = self.history[0][1]
    if delayed is not None and self.on > _DELAY:
      # Limit accumulated correction at approach speed. Recover feedback
      # authority as the low-speed brake response weakens.
      feedback = 0.12 + 0.78 * _smooth((1.95 - speed) / 0.65)
      self.residual = _clip((1.0 - 0.22 * 0.02) * self.residual + 0.02 * feedback * _clip(delayed - slowing, -0.6, 0.6), -0.32, 0.6)

    # Solve a scalar least-squares fit to short-term response, settled response
    # and the previous effort, with weights 0.6, 0.4 and 0.1 respectively.
    predicted_speed = max(0.30, speed - 0.10 * _clip(slowing, -0.4, 1.6))
    gain, bias, grade, transient = _response(predicted_speed)
    transient *= 0.38
    adjusted = demand - bias - 9.81 * pitch * grade
    recent = self.history[-10][0]
    estimate = ((0.6 * (gain + transient) * (adjusted + transient * recent) + 0.4 * gain * adjusted + 0.10 * self.prev) /
                (0.6 * (gain + transient) ** 2 + 0.4 * gain * gain + 0.10))
    fade = _smooth((2.25 - speed) / 0.85) * _smooth((demand - 0.035) / 0.27)
    # Blend back to the steady predictor without jumping at packet 15.
    age = _smooth(self.on / 15.0) * (self.reapply_gain + (1.0 - self.reapply_gain) * _smooth((self.on - 10) / 10.0))
    correction = 0.10 * max(0.0, estimate - demand) * fade * age + self.residual
    easing = _smooth((0.72 - speed + 0.20 * slowing) / 0.38) * _smooth((0.14 - self.demand_rate) / 0.24)
    moving = _smooth((lead - 0.10) / 0.4) * _smooth((gap - 3.0) / 1.5) if isfinite(gap) else 0.0
    extra = _clip(correction * (1.0 - 0.9 * moving * easing) - 0.04 * easing, 0.0, min(1.15, 2.3 * demand))
    effort = max(demand, min(2.1, _clip(demand + extra, self.prev - 0.036, self.prev + 0.022)))
    if prior_brake and self.on > 2:
      effort = _clip(effort, self.prev - 0.035, self.prev + 0.028)
      if abs(effort - self.prev) < _DEADBAND and abs(self.prev - demand) < 1.25:
        effort = self.prev
    return max(demand, effort)

  def step(self, request: float, v: float, a: float, raw: float, pitch: float, equilibrium: float, stopping: bool,
           prior_brake: bool, plan: float | None, gap: float, lead: float) -> tuple[float, bool]:
    """Return a signed acceleration correction and brake request for one 20 ms tick."""
    demand = max(0.0, -request)
    speed = max(0.0, 0.65 * v + 0.35 * raw)
    slowing = -a
    if stopping:
      self.coast_error = 0.0
      self.prev = self.continuous = self._stop(demand, speed, slowing, raw, equilibrium, plan)
      return demand - self.prev, True

    opening = isfinite(gap) and gap > 3.8 and lead > max(0.23, v + 0.10)
    sustain = (not self.stop_ticks and prior_brake and 0.03 < v < 1.03 and demand > 0.045 and self.prev > 0.06 and
               not (opening and demand < 0.17) and slowing < demand + 0.40)
    previous = self.prev
    if self.stop_ticks:
      self._reset_tracking(0.0)
      self.stop_ticks = self.on = 0
      self.prev = demand
    if self.last_demand is not None:
      self.demand_rate += 0.16 * (_clip(50.0 * (demand - self.last_demand), -1.2, 1.2) - self.demand_rate)
    self.last_demand = demand

    # Arbitrate before advancing brake age and history. Do not count a
    # suppressed application as braking, or a sustained command as coasting.
    selected = self._select_brake(demand, speed, slowing, equilibrium, prior_brake) and demand > 0.0
    if prior_brake:
      self.coast_error = 0.0
    else:
      self.coast_error = _clip(0.99 * self.coast_error + 0.02 * _clip(demand - slowing, -0.6, 0.6), 0.0, 0.45)
      if demand < equilibrium and self.coast_error < 0.12 and demand < 0.42 and v > 0.58:
        selected = False
    # An established application can hand back to coast if a moving lead is
    # pulling away and measured slowing already covers the light request.
    if (prior_brake and isfinite(gap) and gap > 4.0 + 1.6 * speed and lead > speed > 0.9 and
        demand < min(0.35, equilibrium - 0.05) and slowing >= demand and self.demand_rate <= 0.0):
      selected = sustain = False
    brake = selected or sustain
    if selected:
      effort = self._moving_effort(demand, speed, slowing, pitch, prior_brake, gap, lead)
    else:
      effort = 0.0
      self.residual = 0.0
      if sustain:
        self.on += 1
        self.off = 0
      else:
        self.off += 1
        self.on = 0
      if demand <= 0.0:
        self.shortfall = 0.0

    # Preserve sub-count corrections through a continuous low-speed brake application.
    if sustain:
      gain = 1.85 + 0.65 * _smooth((speed - 0.37) / 0.25)
      target = self.continuous + 0.02 * gain * _clip(demand + a, -0.35, 0.38)
      target = _clip(target, demand, max(demand, 0.88 + 0.55 * demand))
      if selected:
        target = max(target, effort)
      if opening and self.demand_rate <= 0.0:
        target = min(target, max(demand, self.continuous - 0.012))
      self.continuous = target
      if abs(previous - target) < _DEADBAND:
        target = previous
      effort = max(demand, _clip(target, max(0.0, previous - 0.034), previous + 0.023))
    else:
      self.continuous = effort

    self.prev = effort
    self.history.append((effort, demand if brake else None))
    return (demand - effort if brake else 0.0), brake
