"""Offline diagnostics for contiguous 50 Hz longitudinal control traces.

Supply one Sample per packet with body speed in m/s, command and request in
m/s² (negative for slowing), and optional lead clearance in meters. Use the
decoded brake request bit, independent of the standstill bit. Divide a trace
at missing packets before scoring. No inference of physical brake torque.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

RATE = 50
WINDOW = RATE // 5  # 200 ms
NEAR_REST = 0.05


@dataclass(frozen=True)
class Sample:
  time: float
  speed: float
  command: float
  brake: bool
  request: float
  clearance: float | None = None


@dataclass(frozen=True)
class Variation:
  """Buildup and unloading are positive magnitudes in requested slowing."""
  seconds: float
  buildup: float
  unloading: float
  absolute_net_by_run: float

  @property
  def total(self) -> float:
    return self.buildup + self.unloading

  @property
  def back_and_forth(self) -> float:
    return max(0., self.total - self.absolute_net_by_run)

  @property
  def back_and_forth_per_second(self) -> float | None:
    return self.back_and_forth / self.seconds if self.seconds else None


@dataclass(frozen=True)
class Response:
  request: float
  acceleration: float
  uninterrupted: bool

  @property
  def error(self) -> float:
    """Positive means less slowing than requested under negative demand."""
    return self.acceleration - self.request

  @property
  def absolute_error(self) -> float:
    return abs(self.error)


@dataclass(frozen=True)
class Edge:
  index: int
  kind: str
  release_index: int | None
  gap_speed_change: float | None
  gap_peak_gain: float | None
  response: tuple[Response, ...]
  peak_jerk: float | None
  minimum_clearance: float | None
  clearance_samples: int
  observed_samples: int


@dataclass(frozen=True)
class Activity:
  moving: Variation
  near_rest: Variation
  edges: tuple[Edge, ...]
  unmatched_release: int | None


def _variation(trace: Sequence[Sample], moving: bool) -> Variation:
  # Integrate only intervals with both endpoints braking. Assign a threshold
  # crossing to its ending speed. Reset net change at every phase boundary.
  up = down = net = absolute_net = 0.
  ticks = 0
  for a, b in pairwise(trace):
    if a.brake and b.brake and (b.speed > NEAR_REST) == moving:
      change = a.command - b.command
      up += max(change, 0.)
      down += max(-change, 0.)
      net += change
      ticks += 1
    else:
      absolute_net += abs(net)
      net = 0.
  return Variation(ticks / RATE, up, down, absolute_net + abs(net))


def _edge(trace: Sequence[Sample], i: int, release: int | None) -> Edge:
  kind = "release" if not trace[i].brake else ("first" if release is None else "reapply")
  speed_change = peak_gain = None
  if release is not None:
    speed_change = trace[i].speed - trace[release].speed
    peak_gain = max(s.speed for s in trace[release:i + 1]) - trace[release].speed

  # No synthetic padding. Preserve partial observations as complete bins only.
  section = trace[i:i + 3 * WINDOW + 1]
  clearance = [s.clearance for s in section if s.clearance is not None]
  response = []
  for end in range(WINDOW, len(section), WINDOW):
    start = end - WINDOW
    acceleration = (section[end].speed - section[start].speed) * RATE / WINDOW
    # The command at end affects the following interval.
    uninterrupted = all(s.brake == section[0].brake for s in section[start:end])
    response.append(Response(section[start].request, acceleration, uninterrupted))
  peak_jerk = None
  if len(response) == 3:
    peak_jerk = max(abs(b.acceleration - a.acceleration) for a, b in pairwise(response)) * RATE / WINDOW
  return Edge(i, kind, release, speed_change, peak_gain, tuple(response), peak_jerk,
              min(clearance, default=None), len(clearance), len(section))


def score_braking(trace: Sequence[Sample]) -> Activity:
  """Score one contiguous simulated window, including censored releases.

  An initial brake-on packet has no observed onset. The first rising edge
  after any observed falling edge counts as a reapplication. Clearance refers
  to the observed portion of the 600 ms following each edge.
  """
  for i, s in enumerate(trace):
    if not all(math.isfinite(x) for x in (s.time, s.speed, s.command, s.request)):
      raise ValueError(f"non-finite sample at {i}")
    if s.clearance is not None and not math.isfinite(s.clearance):
      raise ValueError(f"invalid clearance at {i}, use None when unavailable")
    if s.brake not in (True, False):
      raise ValueError(f"invalid brake bit at {i}")
    if i and abs(s.time - trace[i - 1].time - 1 / RATE) > 1e-5:
      raise ValueError(f"nonuniform 50 Hz trace at {i}")

  edges = []
  release = None
  for i, (a, b) in enumerate(pairwise(trace), 1):
    if a.brake != b.brake:
      edges.append(_edge(trace, i, release))
      release = None if b.brake else i
  return Activity(_variation(trace, True), _variation(trace, False), tuple(edges), release)
