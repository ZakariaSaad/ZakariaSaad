"""Observe the on-road rlog as it grows. No live subscriptions or control outputs."""
import heapq
import io
import json
import math
import os
import re
import struct
import time
from collections import Counter
from pathlib import Path

from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import Model, Observer, Sample


class Shadow:
  """Aggregate scored windows, with exactly one update per completed brake event."""
  def __init__(self, model: Model, send, persist=None):
    self.model = model
    self.send = send
    self.persist = persist
    self.observer = Observer(model, self._score)
    self.next_snapshot = -math.inf
    self.totals = Counter()
    self.changed: set[str] = set()
    self.last_update = 0
    self.time = 0.

  def _score(self, row):
    self.changed.add(row["cell"])
    self.totals["windows"] += 1
    for key in ("plan", "request", "command", "measured", "predicted", "prediction_error", "tracking_error", "weight"):
      self.totals[key] += row[key]
    for key in ("baseline", "predicted", "plan"):
      self.totals[key + "_mae"] += abs(row["measured"] - row[key])

  def _report(self, kind, t, **fields):
    try:
      self.send({"event": "insightBrakeShadow", "version": 1, "kind": kind, "drive": self.model.drive, "t": t, **fields})
    except Exception:
      self.observer.counts["log_failure"] += 1

  def snapshot(self, t):
    if t >= self.next_snapshot:
      self.next_snapshot = t + 30.
      self._report("snapshot", t, grid=self.model.summary(), counts=dict(self.observer.counts))

  def _updated(self):
    if self.observer.counts["events"] == self.last_update:
      return
    self.last_update = self.observer.counts["events"]
    n = self.totals.pop("windows")
    means = {key: value / n for key, value in self.totals.items()}
    self._report("brake", self.time, windows=n, means=means, grid=self.model.summary(self.changed))
    self.totals.clear()
    self.changed.clear()
    if self.persist is not None:
      try:
        self.persist(self.model, self.time)
      except OSError:
        self.observer.counts["save_failure"] += 1

  def observe(self, sample: Sample):
    if math.isfinite(sample.t):
      self.time = sample.t
      self.snapshot(sample.t)
    self.observer.observe(sample)
    self._updated()

  def finish(self):
    self.observer.finish()
    self._updated()


def samples(rows, snapshot_at=None):
  """Only label echoed sends. A missing send or echo breaks continuity."""
  latest = {}
  snapshot = None
  pending = None
  interrupted = False
  for t, kind, value in rows:
    if kind == "echo":
      if pending is not None:
        data, sample = pending
        valid = sample.valid and data == value and 0. < t - sample.t <= .020
        yield sample._replace(valid=valid)
        pending = None
    elif kind == "send":
      if pending is not None:
        yield pending[1]._replace(valid=False)
        pending = None
      if snapshot is None or "plan" not in latest:
        interrupted = True
        continue
      ts, (v, raw, a, ok), tc, (cc, pitch, active, pid, enabled), moving = snapshot
      tp, plan = latest["plan"]
      ta, allowed = latest.get("authority", (-math.inf, False))
      valid = (ok and enabled and allowed and moving and not interrupted and t - ts <= .030 and t - tc <= .040
               and t - tp <= .150 and t - ta <= .25)
      interrupted = False
      cmd = (int.from_bytes(value[3:5], "big", signed=True) >> 5) * .01
      gas = int.from_bytes(value[:2], "big", signed=True)
      flags = value[4]
      pending = value, Sample(t, v, raw, a, pitch, cc, cmd, gas, bool(flags & 4), bool(flags & 8), bool(flags & 16),
                              active, pid, valid, plan)
    elif kind == "state":
      if snapshot_at is not None:
        snapshot_at(t)  # Still report the map if longitudinal control is inactive.
      # card samples carControl before publishing carState. Keep that ordering.
      interrupted |= not value[3]
      if "control" in latest:
        tm, moving = latest.get("moving", (-math.inf, False))
        snapshot = (t, value, *latest["control"], moving and t - tm <= .050)
    else:
      if kind == "control":
        interrupted |= not (value[2] and value[3] and value[4])
      elif kind in ("moving", "authority"):
        interrupted |= not value
      latest[kind] = t, value
  if pending is not None:
    yield pending[1]._replace(valid=False)


def save(path, data):
  # A manager transition can interrupt any write. Commit the cursor and map together.
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  tmp = path.with_suffix(".tmp")
  with tmp.open("w") as f:
    json.dump(data, f, allow_nan=False, separators=(",", ":"))
  tmp.replace(path)


class GrowingLog(io.BufferedReader):
  """Wait at a temporary EOF. Only loggerd writes, rotates and closes this file."""
  def __init__(self, file, lock, active):
    super().__init__(file)
    self.lock = lock
    self.active = active

  def read(self, size=-1, /):
    while self.active():
      chunk = super().read(size)
      if chunk:
        return chunk
      if not self.lock.exists():
        # loggerd unlinks the lock just before flushing the last compressed block.
        time.sleep(.1)
        return super().read(size)
      time.sleep(.2)
    return b""


def complete_prefix(buf):
  """Find complete, unpacked Cap'n Proto messages. A zstd block can split any word."""
  offset = 0
  while len(buf) - offset >= 8:
    count = struct.unpack_from("<I", buf, offset)[0] + 1
    if count > 512:
      raise ValueError("invalid segment count")
    header = 8 * (1 + count // 2)
    if offset + header > len(buf):
      break
    words = sum(struct.unpack_from(f"<{count}I", buf, offset + 4))
    size = header + 8 * words
    if size > 8 * 1024**2:
      raise ValueError("oversized record")
    if offset + size > len(buf):
      break
    offset += size
  return offset


def events(path, active):
  import zstandard
  from openpilot.cereal import log

  with GrowingLog(path.open("rb", buffering=0), path.with_suffix(".lock"), active) as source:
    with zstandard.ZstdDecompressor(max_window_size=16 * 1024**2).stream_reader(source) as stream:
      buf = b""
      while chunk := stream.read1(128 * 1024):
        buf += chunk
        end = complete_prefix(buf)
        if end:
          yield from log.Event.read_multiple_bytes(buf[:end])
          buf = buf[end:]
      if buf and active():
        raise ValueError("partial rlog record")


class DisorderedLog(ValueError):
  pass


def ordered(rows):
  # Messages from different sockets can be written out of order. Never use a future state.
  heap = []
  latest = emitted = -math.inf
  for i, row in enumerate(rows):
    if row[0] < emitted or len(heap) >= 2048:
      raise DisorderedLog("late or backlogged brake data")
    latest = max(latest, row[0])
    heapq.heappush(heap, (row[0], i, row))
    # A segment rotation can put messages from different sockets >350 ms apart.
    while heap and heap[0][0] <= latest - 1.:
      emitted, _, current = heapq.heappop(heap)
      yield current
  for _, _, row in sorted(heap):
    yield row


def readings(source, commit, profile_ok):
  from opendbc.car.honda.values import insight_gas_offset_enabled

  matched = False
  for e in source:
    k, t = e.which(), e.logMonoTime * 1e-9
    if k == "initData":
      if e.initData.gitCommit != commit:
        raise ValueError("build mismatch")
      matched = True
    elif k == "carParams":
      if not e.valid or not insight_gas_offset_enabled(e.carParams):
        raise ValueError("profile mismatch")
      profile_ok = True
    elif not matched or not profile_ok:
      continue
    elif k == "pandaStates":
      states = e.pandaStates
      ready = e.valid and len(states) == 1 and states[0].hondaInsightGasOffsetSupported and states[0].controlsAllowedLongitudinal
      yield (t, "authority", ready and not states[0].safetyRxChecksInvalid and not states[0].heartbeatLost)
    elif k == "carControl":
      c = e.carControl
      pitch = c.orientationNED[1] if len(c.orientationNED) == 3 else math.nan
      yield (t, "control", (c.actuators.accel, pitch, c.longActive, c.actuators.longControlState == "pid", e.valid and c.enabled))
    elif k == "longitudinalPlan":
      yield (t, "plan", e.longitudinalPlan.aTarget if e.valid else math.nan)
    elif k == "carState":
      z = e.carState
      valid = e.valid and z.canValid and not (z.standstill or z.gasPressed or z.brakePressed or z.brakeHoldActive or z.parkingBrake or
                                             z.regenBraking or z.espDisabled or z.espActive or z.stockAeb or z.accFaulted or z.canTimeout)
      yield (t, "state", (z.vEgo, z.vEgoRaw, z.aEgo, valid))
    elif k == "can" and e.valid:
      for p in e.can:
        if p.address == 0x158 and p.src == 1:
          yield (t, "moving", len(p.dat) == 8 and int.from_bytes(p.dat[:2], "big") > 0)
        elif p.address == 0x1DF and p.src == 129:
          yield (t, "echo", bytes(p.dat))
    elif k == "sendcan" and e.valid:
      for p in e.sendcan:
        if p.address == 0x1DF and p.src == 1 and len(p.dat) == 8:
          yield (t, "send", bytes(p.dat))
  if not matched or not profile_ok:
    raise ValueError("missing build or profile")


def restore(path, commit, route):
  try:
    if path.stat().st_size < 2**20:
      data = json.loads(path.read_text())
      if data["commit"] == commit:
        model = Model.load(data["model"])
        if data["route"] == route and math.isfinite(data["time"]):
          return model, data["time"]
        model.start_drive()
        return model, -math.inf
  except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
    pass
  model = Model()
  model.start_drive()
  return model, -math.inf


def follow(root: Path, route: str, commit: str, path: Path, send, active):
  if not re.fullmatch(r"[a-f0-9]{8}--[a-f0-9]{10}", route) or not re.fullmatch(r"[a-f0-9]{40}", commit):
    return

  def persist(model, t):
    save(path, {"commit": commit, "route": route, "time": t, "model": model.dump()})

  model, resume = restore(path, commit, route)
  shadow = Shadow(model, send, persist)
  shadow.next_snapshot = resume
  number = 0
  while active():
    log_path = root / f"{route}--{number}" / "rlog.zst"
    if not log_path.exists():
      time.sleep(.25)
      continue
    rows = readings(events(log_path, active), commit, number > 0)
    try:
      for sample in samples(ordered(rows), shadow.snapshot):
        if sample.t > resume:
          shadow.observe(sample)
    except DisorderedLog:
      # Drop the suspect remainder. Never label a window across the gap.
      shadow.observer.counts["disordered_segments"] += 1
      shadow.finish()
    finally:
      rows.close()
    number += 1


def limit_worker_memory():
  # Linux only, inside the forked worker. Include inherited mappings in the
  # baseline; leave room for zstd, Cap'n Proto and a partial 8 MiB record.
  import resource

  pages = int(Path("/proc/self/statm").read_text().split()[0])
  limit = pages * os.sysconf("SC_PAGE_SIZE") + 128 * 1024**2
  soft, hard = resource.getrlimit(resource.RLIMIT_AS)
  if soft == resource.RLIM_INFINITY or soft > limit:
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


def main():
  from openpilot.common.hardware.hw import Paths
  from openpilot.common.params import Params
  from openpilot.common.swaglog import cloudlog

  os.nice(19)
  if hasattr(os, "SCHED_IDLE"):
    try:
      os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except OSError:
      pass  # Already at the lowest nice priority.
  limit_worker_memory()
  params = Params()
  commit = os.environ.get("GIT_COMMIT", "")
  while not (route := params.get("CurrentRoute")):
    if params.get_bool("IsOffroad"):
      return
    time.sleep(.25)

  def active():
    return not params.get_bool("IsOffroad") and params.get("CurrentRoute") == route

  try:
    follow(Path(Paths.log_root()), route, commit, Path("/data/insight_brake_shadow/state.json"), cloudlog.debug, active)
  except Exception as exc:
    # Optional analysis stops on bad logs. Never retry in a tight loop or signal controls.
    cloudlog.debug({"event": "insightBrakeShadow", "kind": "skipped", "reason": type(exc).__name__})
