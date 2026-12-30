"""Near-rest command continuity for the signed-offset Insight."""
from opendbc.car.honda.insight_stop import StopIntent, StopResponse


class HoldTransition:
  def __init__(self):
    self.last_ns = self.sent_ns = 0
    self.frame = -3
    self.output = 0.
    self.ready = self.prime = False

  def observe(self, now_ns: int, stop: StopResponse, intent: StopIntent | None, speed: float, raw: float, accel: float, braking: bool):
    # StopResponse has already checked authority, input freshness and speed plausibility.
    # Any withdrawal between sends invalidates the reference, even if it lasts only 10 ms.
    valid = (stop.last_ns == now_ns and now_ns > 0 and braking and accel < 0. and intent is not None
             and max(intent.plan, intent.model) < 0. and max(abs(speed), abs(raw)) < .10)
    self.ready = valid and stop.acquire and not stop.retain
    self.prime = valid and stop.retain and intent is not None and intent.slowing
    if not (self.ready or self.prime) or not 0 < now_ns - self.last_ns <= 50_000_000:
      self.frame = -3
    self.last_ns = now_ns

  def apply(self, frame: int, command: float, braking: bool) -> float:
    # Keep the native command in all PID, launch, latch and learner state. Only
    # the last transmitted command provides a reference for another hold send.
    eligible = braking and (self.ready or self.prime) and -3.5 <= command < 0.
    if eligible and self.ready and frame == self.frame + 2 and 0 < self.last_ns - self.sent_ns <= 50_000_000:
      # Leave small releases alone. Pass at least half of any larger release
      # through now, so a sudden departure has less extra braking to unwind.
      release = command - self.output
      if release > .14:
        command -= min(release - .14, .5 * release, .30)
    self.frame = frame if eligible else -3
    self.sent_ns = self.last_ns
    self.output = command
    return command
