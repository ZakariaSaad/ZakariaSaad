"""Read the Insight shadow checkpoint once. Only a frozen residual grid reaches controls."""
import json
import math
import os
import re
import stat
import time
from pathlib import Path
from statistics import median, pstdev
from typing import NamedTuple

from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import EFFORT, MAX_AGE, MPH, SPEED, Model, weights

_ROUTE = r"[a-f0-9]{8}--[a-f0-9]{10}"
_MAX_BYTES = 128 * 1024  # 80 cells, up to 32 votes per cell
_MAX_AGE_NS = 30 * 86400 * 10**9


class BrakePrior(NamedTuple):
  grid: tuple[tuple[float | None, ...], ...]

  def __call__(self, v: float, command: float) -> float:
    if not (MPH <= v < 2.65 and EFFORT[0] <= -command <= EFFORT[-1]):
      return 0.
    speeds, efforts = weights(SPEED, v), weights(EFFORT, -command)
    i = max(speeds, key=lambda p: p[1])[0]
    j = max(efforts, key=lambda p: p[1])[0]
    if self.grid[i][j] is None:
      return 0.
    # Unsupported neighbors have zero weight. Never transfer their share to another cell.
    delta = sum(w * z * (self.grid[a][b] or 0.) for a, w in speeds for b, z in efforts)
    return min(.16, max(0., delta * min(1., (2.65 - v) / .60)))


def _residual(drive, rows):
  # Same support and uncertainty weighting as Model.predict, before speed fade.
  n, routes = len(rows), len({d for d, _ in rows})
  if n < 3 or routes < 2:
    return None
  values = [x for _, x in rows]
  support = n / (n + 6.) * min(1., routes / 3.) * (1. - (drive - rows[-1][0]) / MAX_AGE)
  return support * median(values) / (1. + (pstdev(values) / .20)**2)


def _unique(pairs):
  obj = dict(pairs)
  if len(pairs) != len(obj):
    raise ValueError("duplicate checkpoint key")
  return obj


def _read(path: Path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  try:
    info = os.fstat(fd)
    # The worker's cursor is monotonic within one boot. Only compare wall time with file mtime.
    if not (stat.S_ISREG(info.st_mode) and 0 < info.st_size <= _MAX_BYTES and 0 <= time.time_ns() - info.st_mtime_ns <= _MAX_AGE_NS):
      raise ValueError("invalid brake checkpoint")
    raw = os.read(fd, info.st_size + 1)
    if len(raw) != info.st_size:
      raise ValueError("incomplete brake checkpoint")
    return json.loads(raw, object_pairs_hook=_unique)
  finally:
    os.close(fd)


def load_brake_prior(commit: str, route: str, path: Path = Path("/data/insight_brake_shadow/state.json")) -> BrakePrior | None:
  """Load only checkpoints from the running build. Missing or suspect history means no prior."""
  try:
    if not re.fullmatch(r"[a-f0-9]{40}", commit) or (route not in ("", None) and not re.fullmatch(_ROUTE, route)):
      return None
    data = _read(path)
    if data["commit"] != commit or not re.fullmatch(_ROUTE, data["route"]):
      return None
    if type(data["time"]) not in (int, float) or not math.isfinite(data["time"]) or data["time"] <= 0.:
      return None
    state = data["model"]
    if type(state["version"]) is not int or any(not isinstance(rows, list) for rows in state["cells"].values()):
      return None
    model = Model.load(state)
    if any(rows[0][0] < 1 for rows in model.cells.values() if rows):
      return None
    # Before loggerd publishes CurrentRoute, conservatively age the previous checkpoint once.
    if route != data["route"]:
      model.start_drive()
    grid = tuple(tuple(_residual(model.drive, model.cells.get(f"{i},{j}", ())) for j in range(len(EFFORT))) for i in range(len(SPEED)))
    return BrakePrior(grid) if any(x is not None for row in grid for x in row) else None
  except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
    return None
