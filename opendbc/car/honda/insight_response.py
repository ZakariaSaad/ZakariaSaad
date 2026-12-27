"""Insight low-speed brake compensation. Inputs are SI units."""
import math
from collections import deque

import numpy as np


def no_lead_decel(sm, controls, now_ns):
  # A missing radar message is not evidence of an empty road.
  for source, name in ((sm, "modelV2"), (sm, "longitudinalPlan"), (sm, "radarState"), (controls, "carControl")):
    stamp = source.logMonoTime[name]
    if not (source.valid[name] and source.alive[name] and 0 < stamp <= now_ns and now_ns - stamp <= 150_000_000):
      return False

  plan, radar = sm["longitudinalPlan"], sm["radarState"]
  # Fresh publications can still reference an old model frame.
  if not all(0 < stamp <= now_ns and now_ns - stamp <= 150_000_000 for stamp in (plan.modelMonoTime, radar.mdMonoTime)):
    return False
  errors = radar.radarErrors
  model = sm["modelV2"]
  if len(model.leadsV3) < 2 or errors.canError or errors.radarFault or errors.wrongConfig or errors.radarUnavailableTemporary:
    return False
  model_accel = model.action.desiredAcceleration
  return (not (plan.hasLead or radar.leadOne.present or radar.leadTwo.present)
          and math.isfinite(model_accel) and model_accel < 0.
          and math.isfinite(plan.aTarget) and plan.aTarget < 0.)


class Response:
  def __init__(self):
    self.history = deque(maxlen=25)  # 500 ms of request history at 50 Hz, independent of planner delay
    self.reset()

  def reset(self):
    self.history.clear()
    self.bias = 0.
    self.creep_start_ns = 0
    self.creep_last_ns = 0
    self.creep_target = 0.
    self.creep_extra = 0.

  def observe_creep(self, target, now_ns):
    # Check every 100 Hz control frame, including those between ACC sends.
    # Never bank elapsed time across a dropout, a clock jump or a lost condition.
    eligible = math.isfinite(target) and target < 0.
    self.creep_target = target if eligible else 0.
    if not eligible or not self.creep_last_ns or not 0 < now_ns - self.creep_last_ns <= 50_000_000:
      self.creep_start_ns = now_ns if eligible else 0
    self.creep_last_ns = now_ns if eligible else 0
    steps = (now_ns - self.creep_start_ns) // 200_000_000 if eligible else 0
    self.creep_extra = min(.30, steps * .05)

  def update(self, request, native, speed, accel):
    if request >= 0.:
      self.reset()
      # Reduce only positive propulsion, retaining any existing brake release ramp.
      trim = .20 * max(0., 1. - speed / .65)
      return min(native, max(.6 * request, request - trim))

    # Align filtered aEgo with the earlier request. Bound and leak the residual.
    if len(self.history) == self.history.maxlen:
      error = accel - self.history[0]
      self.bias = max(-.25, min(.30, .99 * self.bias + .02 * .7 * error))
    self.history.append(request)

    # Step the current planner target before the brake-loss map. Keep the
    # added demand out of feedback history and preserve stronger native stops.
    if self.creep_extra > 0.:
      request = min(request, self.creep_target - self.creep_extra)

    # Moving brake command shortfall. Taper through light demand and back to native.
    loss = float(np.interp(speed, [.33, .60, .83, 1.23, 1.55, 2.05, 2.65], [.62, .42, .22, .19, .16, .09, .06]))
    taper = min(1., -request / .30)
    # Near 1 mph, gentle braking can leave the Insight creeping. Restore part of
    # the tapered correction, keeping the near-coast and full-demand ends intact.
    if speed < .83 and .06 < -request < .30:
      low_speed = min(1., (.83 - speed) / .38)
      taper += low_speed * ((-request - .06) / .24) * (1. - taper)
    # Add a separable speed/demand surface for the shortfall around 1 mph.
    # Leave near-coast demand, hard braking and the upper blend unchanged.
    speed_loss = float(np.interp(speed, [.16, .35, .55, .70, .95, 1.25], [.09, .12, .17, .10, .02, 0.]))
    demand = float(np.interp(-request, [0., .10, .17, .24, .40, .60, .95, 1.50], [0., 0., .42, .97, 1., .78, .39, 0.]))
    correction = loss * taper + speed_loss * demand
    extra = max(0., correction + taper * self.bias)
    weight = min(1., (2.65 - speed) / .60)
    return native + weight * (request - extra - native)
