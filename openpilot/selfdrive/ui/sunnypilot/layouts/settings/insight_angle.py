"""Shared labels and ranges for the two Insight angle-mode settings panels."""
from typing import NamedTuple

from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps import atm_settings

ANGLE_DESCRIPTION = "Steer by wheel angle with the Insight angle-mode EPS. Applies at the next car start."


class AngleSetting(NamedTuple):
  key: str
  title: str
  description: str
  maximum: int
  step: int
  unit: str
  parked_only: bool = False


ANGLE_SETTINGS = (
  AngleSetting("HondaEpsAngleRateLimit", "Steering Angle Rate Limit", "Limit the speed of the angle target. Zero disables this cap.",
               170, 10, "°/s"),
  AngleSetting("HondaMinSteerSpeed", "Minimum Steer Speed", "Steering is available above this speed. Zero allows steering at a stop.",
               25, 1, "mph"),
  AngleSetting("NrdrClarityAngleLookaheadMs", "Steering Prediction Time",
               "Preview time for a timed steering action. Zero uses normal model timing. Applies at the next start.",
               400, 5, "ms", True),
)


def saved_value(params, setting):
  try:
    value = int(params.get(setting.key, return_default=True))
  except (OSError, TypeError, ValueError, OverflowError):
    value = int(params.get_default_value(setting.key))
  if setting.key == "HondaEpsAngleRateLimit":
    value = min(value, setting.maximum)
  return value


def can_edit(setting, state):
  return atm_settings.tuning_available(state.CP) and (not setting.parked_only or state.is_offroad())
