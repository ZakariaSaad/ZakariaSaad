"""Insight ATM driver input reporting and angle sender preferences."""
from dataclasses import dataclass

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.common.conversions import Conversions as CV

# angle mode's press detector (it only reports: the EPS owns the override law), stock-1200 units, fixed values
ANGLE_OVERRIDE_START_TORQUE = 1560   # a press starts above this
ANGLE_OVERRIDE_END_TORQUE = 624      # and ends once torque stays under this for RELEASE_HOLD_S
# Steering Angle Rate Limit ceiling (HondaEpsAngleRateLimit, deg/s): the Clarity EPS's own reference slew limit is about 170
# deg/s, so a higher cap changes nothing; a saved value above it is clamped when read
ANGLE_RATE_LIMIT_MAX_DEG_S = 170.0


@dataclass(frozen=True)
class ModifiedEpsSettings:
  min_steer_speed_mph: int = 1           # HondaMinSteerSpeed, no steering below this (0 = no speed gate)
  angle_rate_limit_deg_s: float = 170.0  # HondaEpsAngleRateLimit, angle mode: cap on the target's rate in CarController (0 = off)


DEFAULT_SETTINGS = ModifiedEpsSettings()


def current_settings(source) -> ModifiedEpsSettings:
  return source.current() if source is not None else DEFAULT_SETTINGS


# Angle mode (the EPS owns the override law; CarState runs this detector on the fixed ANGLE_OVERRIDE_* levels): both levels
# rise in sharp turns, by ANGLE_THRESHOLD_SCALE (the levels are the straight-road values, up to 5 deg).
ANGLE_THRESHOLD_BP = [5., 15., 45.]       # |steering angle| deg
ANGLE_THRESHOLD_SCALE = [1.0, 1.08, 1.28]


def angle_mode_threshold(threshold: float, steering_angle_deg: float) -> float:
  return threshold * float(np.interp(abs(steering_angle_deg), ANGLE_THRESHOLD_BP, ANGLE_THRESHOLD_SCALE))


# A press starts once |torque| exceeds the start level and ends once it has stayed under the end level for
# RELEASE_HOLD_S. Hysteresis avoids flicker while the driver is steering.
RELEASE_HOLD_S = 0.1


class SteeringPressedHysteresis:
  def __init__(self):
    self.pressed = False
    self.below_s = 0.0

  def update(self, steering_torque: float, start: float, end: float) -> bool:
    if not self.pressed:
      self.pressed = abs(steering_torque) > start
      self.below_s = 0.0
    else:
      self.below_s = self.below_s + DT_CTRL if abs(steering_torque) < min(end, start) else 0.0
      self.pressed = self.below_s < RELEASE_HOLD_S - 1e-6
    return self.pressed


def below_min_steer_speed(v_ego: float, min_steer_speed_mph: float) -> bool:
  """Zero disables the speed gate so tiny negative estimates at standstill cannot clear the request."""
  return min_steer_speed_mph > 0 and v_ego < min_steer_speed_mph * CV.MPH_TO_MS
