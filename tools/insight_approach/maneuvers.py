"""Maneuver and tracking diagnostics on contiguous, aligned 50 Hz speed arrays."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

if __package__:
  from .insight_metrics import NEAR_REST, RATE
else:
  from insight_metrics import NEAR_REST, RATE

MPH = 0.44704


@dataclass(frozen=True)
class Pause:
  """Half-open sample interval. At a trace boundary its duration is censored."""
  start: int
  end: int
  left_censored: bool
  right_censored: bool

  @property
  def confirmed(self) -> bool:
    # Fifty intervals require 51 consecutive observations.
    return self.end - self.start >= RATE + 1

  def confirmed_before(self, cut: int) -> bool:
    """Use only samples with indices strictly below the exclusive cutoff."""
    return min(self.end, cut) - self.start >= RATE + 1

  def crosses(self, cut: int) -> bool:
    return self.start < cut < self.end

  @property
  def observed_span_s(self) -> float:
    return (self.end - self.start - 1) / RATE


def pauses(speed: Sequence[float]) -> tuple[Pause, ...]:
  """Keep all visits below 0.05 m/s, including brief dips and partial holds."""
  result = []
  start = None
  for i, v in enumerate(speed):
    if not math.isfinite(v) or v < 0:
      raise ValueError(f"expected a finite speed magnitude at {i}")
    if v < NEAR_REST:
      if start is None:
        start = i
    elif start is not None:
      result.append(Pause(start, i, start == 0, False))
      start = None
  if start is not None:
    result.append(Pause(start, len(speed), start == 0, True))
  return tuple(result)


@dataclass(frozen=True)
class Error:
  samples: int
  planner_mae: float | None
  model_mae: float | None


@dataclass(frozen=True)
class Comparison:
  reference: Error
  candidate: Error
  reference_moving: Error
  candidate_moving: Error
  reference_matched: Error
  candidate_matched: Error
  only_reference_near_rest: int
  only_candidate_near_rest: int
  both_near_rest: int


def compare_tracking(recorded: Sequence[float], planner: Sequence[float], model: Sequence[float],
                     reference: Sequence[float], candidate: Sequence[float], *,
                     limit: float = 4 * MPH, tolerance: float = .05) -> Comparison:
  """Compare aligned speed traces against the same recorded acceleration requests.

  Sample every 100 ms. Compare acceleration over +160 to +360 ms with
  the request at the anchor. Use only the original observation window.
  """
  if not (math.isfinite(limit) and limit > NEAR_REST and math.isfinite(tolerance) and tolerance > 0):
    raise ValueError("invalid speed limit or matching tolerance")
  if not all(len(x) == len(recorded) for x in (planner, model, reference, candidate)):
    raise ValueError("all inputs must share one clock and length")
  for i, row in enumerate(zip(recorded, reference, candidate, planner, model, strict=True)):
    if not all(math.isfinite(x) for x in row) or min(row[:3]) < 0:
      raise ValueError(f"invalid speed or request at {i}")

  def moving(v: Sequence[float], i: int) -> bool:
    return NEAR_REST < v[i] < limit and v[i + 18] > NEAR_REST and planner[i] < -.02

  def errors(speed: Sequence[float], ticks: list[int]) -> Error:
    if not ticks:
      return Error(0, None, None)
    plan = action = 0.
    for j in ticks:
      acceleration = (speed[j + 18] - speed[j + 8]) / .2
      plan += abs(acceleration - planner[j])
      action += abs(acceleration - model[j])
    return Error(len(ticks), plan / len(ticks), action / len(ticks))

  anchors = range(0, len(recorded) - 18, 5)
  fixed = [i for i in anchors if moving(recorded, i)]
  ref = [i for i in anchors if moving(reference, i)]
  cand = [i for i in anchors if moving(candidate, i)]
  matched = []
  ref_only = cand_only = both = 0
  for i in fixed:
    r = reference[i + 18] < NEAR_REST
    c = candidate[i + 18] < NEAR_REST
    if r and c:
      both += 1
    elif r:
      ref_only += 1
    elif c:
      cand_only += 1
    elif abs(reference[i] - candidate[i]) < tolerance:
      matched.append(i)

  return Comparison(errors(reference, fixed), errors(candidate, fixed), errors(reference, ref), errors(candidate, cand),
                    errors(reference, matched), errors(candidate, matched), ref_only, cand_only, both)
