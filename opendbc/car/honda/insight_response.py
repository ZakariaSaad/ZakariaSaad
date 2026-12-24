"""Offline Insight experiment. Inputs are SI units, sampled at 50 Hz."""
from collections import deque

import numpy as np


class Response:
  def __init__(self):
    self.history = deque(maxlen=19)
    self.bias = 0.

  def reset(self):
    self.history.clear()
    self.bias = 0.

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

    # Moving brake command shortfall. Taper through light demand and back to native.
    loss = float(np.interp(speed, [.33, .60, .83, 1.23, 1.55, 2.05, 2.65], [.62, .42, .22, .19, .16, .09, .06]))
    extra = min(1., -request / .30) * max(0., loss + self.bias)
    weight = min(1., (2.65 - speed) / .60)
    return native + weight * (request - extra - native)
