"""Insight braking only. Flag suspect speed-derived feedback, never infer a stop or a departure."""
import math
from collections import deque

from opendbc.can import CANParser

MAX_AGE_NS = 50_000_000


class MotionSignal:
  """Read the optional 0x130 word without adding a dependency to the car's canValid checks."""
  def __init__(self, dbc_name, bus):
    self.parser = CANParser(dbc_name, [("GAS_PEDAL_2", 100)], bus)
    self.last_ns = self.invalid_until = 0
    self.sample: tuple[int, float] | None = None

  def update(self, packets):
    for stamp, frames in packets:
      # Multiple sequential PT frames may share one CAN batch timestamp.
      previous_batch = self.last_ns
      for address, data, bus in frames:
        if address != 0x130 or bus != self.parser.bus:
          continue
        # Reject even a single counter miss. Invalidate across the intervening 100 Hz tick too.
        if (len(data) != 8 or stamp <= previous_batch or
            not self.parser.update([(stamp, [(address, data, bus)])]) or self.parser.message_states[address].counter_fail):
          self.invalid_until = max(stamp, self.last_ns) + MAX_AGE_NS
          self.sample = None
        elif stamp > self.invalid_until:
          self.sample = stamp, self.parser.vl[address]["ENGINE_TORQUE_ESTIMATE"]
        self.last_ns = max(stamp, self.last_ns)
    return self.sample


class MotionQuality:
  """Once per 50 Hz send during continuous braking. For diagnostics only.

  On this hybrid the physical meaning of 0x130 is unconfirmed. A fast transition
  can lower the rebound threshold briefly. It cannot flag a monotonic approach.
  """
  def __init__(self):
    self.speed: deque[tuple[int, float]] = deque(maxlen=20)
    self.words: deque[tuple[int, float]] = deque(maxlen=7)
    self.reset()

  def reset(self):
    self.assisted = False
    self.speed.clear()
    self.words.clear()
    self.watch_until = self.flag_until = self.rearm_ns = 0

  def update(self, now_nanos: int, raw_speed: float, sample: tuple[int, float] | None, eligible: bool) -> bool:
    self.assisted = False
    if not eligible or not 0.06 < raw_speed < 0.90 or not math.isfinite(now_nanos) or now_nanos <= 0:
      self.reset()
      return False
    if self.speed and not 5_000_000 < now_nanos - self.speed[-1][0] < 40_000_000:
      self.reset()
    self.speed.append((now_nanos, raw_speed))

    if (sample is None or not 0 < sample[0] <= now_nanos <= sample[0] + MAX_AGE_NS
        or not -2000 <= sample[1] <= 2000 or (self.words and sample[0] <= self.words[-1][0] and sample != self.words[-1])):
      self.words.clear()
      self.watch_until = 0
    elif not self.words or sample != self.words[-1]:
      self.words.append(sample)
      if (len(self.words) == 7 and 80_000_000 < sample[0] - self.words[0][0] < 160_000_000
          and raw_speed < 0.715 and self.words[0][1] <= 0 and sample[1] >= 100):
        self.watch_until = now_nanos + 160_000_000

    # A small deadband keeps a brief crossing from truncating a confirmed rebound.
    if raw_speed >= 0.50:
      self.flag_until = 0
      return False
    if now_nanos < self.rearm_ns:
      return now_nanos < self.flag_until
    if raw_speed >= 0.48:
      return False

    recent = min(v for ts, v in self.speed if now_nanos - ts <= 120_000_000)
    rise = raw_speed - recent
    if rise < 0.035 or not any(v - recent >= 0.14 for ts, v in self.speed if 120_000_000 < now_nanos - ts <= 340_000_000):
      return False
    if rise < 0.055:
      # The optional signal can only qualify this send. Never latch on a weak rebound.
      self.assisted = now_nanos < self.watch_until
      return self.assisted

    self.flag_until = now_nanos + 180_000_000
    self.rearm_ns = now_nanos + 360_000_000
    return True
