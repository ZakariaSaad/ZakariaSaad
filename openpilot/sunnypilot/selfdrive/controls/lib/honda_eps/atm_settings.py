"""Drive-latched Insight angle selection and live EPS controller preferences."""
import math
import time

from opendbc.car.honda.honda_meps_angle_mode import ANGLE_MODE_PARAM, angle_image, angle_mode
from opendbc.car.honda.values import CAR
from opendbc.car.honda.modified_eps import ANGLE_RATE_LIMIT_MAX_DEG_S, DEFAULT_SETTINGS, ModifiedEpsSettings

REFRESH_NS = 1_000_000_000


def requested(params) -> bool:
  """Read the saved startup choice, including the donor's default on an unreadable key."""
  try:
    value = params.get(ANGLE_MODE_PARAM, return_default=True)
  except Exception:
    return True
  return True if value is None else bool(value)


def insight_angle_image(cp) -> bool:
  return getattr(cp, "brand", None) == "honda" and getattr(cp, "carFingerprint", None) == CAR.HONDA_INSIGHT and angle_image(cp)


def selected(cp) -> bool:
  return insight_angle_image(cp) and angle_mode(cp)


def tuning_available(cp) -> bool:
  return selected(cp) and not (cp.passive or cp.dashcamOnly or cp.notCar)


def _number(params, key, fallback, lo, hi):
  try:
    value = float(params.get(key, return_default=True))
  except (TypeError, ValueError, OverflowError, RuntimeError):
    return fallback
  return min(max(value, lo), hi) if math.isfinite(value) else fallback


def read_settings(params) -> ModifiedEpsSettings:
  d = DEFAULT_SETTINGS
  return ModifiedEpsSettings(
    min_steer_speed_mph=int(_number(params, "HondaMinSteerSpeed", d.min_steer_speed_mph, 0, 45)),
    angle_rate_limit_deg_s=min(_number(params, "HondaEpsAngleRateLimit", d.angle_rate_limit_deg_s, 0.0, ANGLE_RATE_LIMIT_MAX_DEG_S),
                               ANGLE_RATE_LIMIT_MAX_DEG_S),
  )


class ModifiedEpsPreferences:
  def __init__(self, params, clock=time.monotonic_ns):
    self.params = params
    self.clock = clock
    self.value = read_settings(params)
    self.read_ns = clock()

  def current(self) -> ModifiedEpsSettings:
    now = self.clock()
    if now - self.read_ns >= REFRESH_NS:
      self.value = read_settings(self.params)
      self.read_ns = now
    return self.value
