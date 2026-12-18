"""VSA yaw calibration for Insight angle-mode feedback."""
DBC_SCALE = 0.25   # deg/s per count, as the DBC decodes it
DBC_ZERO = 512.0   # counts

RIGHT_LOSS_BP = (3.0, 5.0)  # counts from zero over which the clockwise under-read comes in

SETTLE_FRAMES = 50    # 0.5 s after the wheels stop before readings count
LEARN_FRAMES = 200    # 2 s of standstill readings before the zero is replaced
MAX_ZERO_OFFSET = 8.0  # counts (2 deg/s) from nominal; anything further is a fault, not a zero


def yaw_rate_deg_s(counts_from_zero: float, scale: float, right_loss: float = 0.0) -> float:
  """Yaw rate in deg/s, clockwise-positive, from counts relative to the zero."""
  lo, hi = RIGHT_LOSS_BP
  return counts_from_zero * scale + right_loss * min(max((counts_from_zero - lo) / (hi - lo), 0.0), 1.0)


class YawRateCalibration:
  def __init__(self, scale: float, zero: float, right_loss: float = 0.0):
    self.scale = scale
    self.zero = zero
    self.right_loss = right_loss
    self.stopped_frames = 0
    self.total = 0.0
    self.samples = 0

  def update(self, dbc_yaw_rate_deg_s: float, standstill: bool) -> float:
    """Returns the yaw rate in deg/s, clockwise-positive like the DBC signal."""
    counts = DBC_ZERO + dbc_yaw_rate_deg_s / DBC_SCALE
    if standstill:
      self.stopped_frames += 1
      if self.stopped_frames > SETTLE_FRAMES:
        self.total += counts
        self.samples += 1
        zero = self.total / self.samples
        if self.samples >= LEARN_FRAMES and abs(zero - DBC_ZERO) <= MAX_ZERO_OFFSET:
          self.zero = zero
    else:
      self.stopped_frames, self.total, self.samples = 0, 0.0, 0
    return yaw_rate_deg_s(counts - self.zero, self.scale, self.right_loss)
