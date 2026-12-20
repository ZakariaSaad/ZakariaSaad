import numpy as np
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = [-0.5, 1.0]  # m/s the plan runs ahead of holding the current speed: no boost at 0.5 behind, full boost at 1 ahead


def get_accel_boost(personality=log.LongitudinalPersonality.standard):
  # extra accel on top of the model's in m/s^2, and the extra fraction of the model's accel when speeding up
  # Historical logs on this branch may contain the retired fourth personality.
  if personality == log.LongitudinalPersonality.relaxed or getattr(personality, 'raw', personality) == 3:
    return 0.0, 0.0
  elif personality==log.LongitudinalPersonality.standard:
    return 0.15, 0.1
  elif personality==log.LongitudinalPersonality.aggressive:
    return 0.3, 0.2
  else:
    raise NotImplementedError("Longitudinal personality not supported")


class AccelBoost:
  def __init__(self, dt=DT_MDL, *, openpilot_longitudinal=False):
    self.openpilot_longitudinal = openpilot_longitudinal
    self.decelerating_approach = False
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)  # smooths 1-3 frame blips in the plan
    self.bias_filter = FirstOrderFilter(0.0, 1.0, dt)  # the bias drops at once when the plan slows and comes back over ~1 s

  def reset(self):
    self.decelerating_approach = False
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0

  def update(self, sm, output_a_target_e2e, curve_offset):
    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
    pos = sm['modelV2'].position
    # m/s the plan's average speed over the next 10 s (distance / time) runs ahead of the current speed
    plan_ahead = pos.x[-1] / pos.t[-1] - max(sm['carState'].vEgo, 1.0) if len(pos.x) else PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)
    gate = np.interp(self.plan_ahead_filter.x, PLAN_GATE, [0.0, 1.0]) if curve_offset == 0.0 else 0.0  # clear road ahead, none while slowing for a curve
    self.bias_filter.x = min(self.bias_filter.x, bias * gate)  # drop at once when a slowdown shows up in the plan
    self.bias_filter.update(bias * gate)  # come back slowly once it clears

    gas_boost = gate * gain * max(output_a_target_e2e, 0.0)  # boost gas only while the road ahead is clear, braking is left to the model
    return output_a_target_e2e + gas_boost + self.bias_filter.x

  def limit_approach_boost(self, sm, model_accel, boosted_accel):
    cs = sm['carState']
    active = self.openpilot_longitudinal and sm['carControl'].longActive and not cs.gasPressed and not cs.brakePressed
    requested = sm['modelV2'].action.desiredAcceleration
    if not active or cs.standstill or cs.vEgo <= 0. or requested > 0.:
      self.decelerating_approach = False
    elif cs.vEgo > 5.0 * CV.MPH_TO_MS:
      self.decelerating_approach = cs.aEgo < 0.
    elif self.decelerating_approach:
      # Keep the existing rolling approach protection, including a zero request.
      return model_accel

    # A restart may never arm the rolling approach guard. Keep the model's
    # deceleration even if the longer-horizon plan still carries launch bias.
    if active and cs.vEgo <= 5.0 * CV.MPH_TO_MS and requested < 0.:
      return model_accel
    return boosted_accel
