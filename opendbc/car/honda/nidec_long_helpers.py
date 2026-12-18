"""Longitudinal helpers shared with the Bosch Insight controller."""

NIDEC_SET_SPEED_MARGIN = 2.0


def nidec_set_speed_governed(v_ego: float, v_cruise: float, margin: float = NIDEC_SET_SPEED_MARGIN) -> bool:
  """Exclude observations near the set-speed governor from wind learning."""
  return v_ego >= v_cruise - margin


INSIGHT_BRAKE_FORCE_ON = -0.12
INSIGHT_BRAKE_FORCE_RELEASE = -0.02


def update_insight_braking(braking: bool, gas_pedal_force: float, long_active: bool) -> bool:
  """Brake request state: on below INSIGHT_BRAKE_FORCE_ON, off above INSIGHT_BRAKE_FORCE_RELEASE, held in between."""
  if not long_active:
    return False
  if braking:
    return gas_pedal_force <= INSIGHT_BRAKE_FORCE_RELEASE
  return gas_pedal_force < INSIGHT_BRAKE_FORCE_ON


def governing_set_speed(cruise_speed: float, hud_set_speed: float) -> float:
  """Set speed (m/s) for nidec_set_speed_governed: the PCM's cruiseState.speed, or openpilot's own
  hudControl.setSpeed when the car reports no cruise speed."""
  return cruise_speed if cruise_speed > 0.0 else hud_set_speed


class InsightCoastLog:
  """Logged only, never actuates. Marks frames where long is active, the brake hysteresis is not
  braking and the signed pedal demand is below zero (no gas, no brake: coasting). Returns one
  carlog line on coast entry and one on exit (with duration), so the 100 Hz loop logs per event."""

  def __init__(self):
    self.coasting = False
    self.start_frame = 0
    self.min_force = 0.0

  def update(self, frame, long_active, braking, gas_pedal_force, v_ego, set_speed, parts):
    coast = bool(long_active) and not braking and gas_pedal_force < 0.0
    msg = None
    if coast and not self.coasting:
      self.start_frame = frame
      self.min_force = gas_pedal_force
      accel, wind, hill, offset = parts
      msg = (f"INSIGHT_COAST enter force={gas_pedal_force:.3f} accel={accel:.3f} wind={wind:.3f} hill={hill:.3f} " +
             f"offset={offset:.3f} vEgo={v_ego:.2f} set={set_speed:.2f}")
    elif coast:
      self.min_force = min(self.min_force, gas_pedal_force)
    elif self.coasting:
      reason = "brake" if braking else ("inactive" if not long_active else "gas")
      msg = (f"INSIGHT_COAST exit reason={reason} dur={(frame - self.start_frame) / 100.:.2f}s " +
             f"min_force={self.min_force:.3f} vEgo={v_ego:.2f} set={set_speed:.2f}")
    self.coasting = coast
    return msg
