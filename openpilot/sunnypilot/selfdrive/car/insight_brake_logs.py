"""Offroad only. Read closed local rlogs, never subscribe to live streams or publish."""
import json
import math
import os
import re
import time
from collections import deque
from pathlib import Path

from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import Model, Observer, Sample

MAX_BYTES = 128 * 1024 * 1024


def segment(path: Path, commit: str, profile_ok):
  """Keep only compact sensor, timestamp and CAN tuples. Reject foreign builds."""
  import zstandard
  from openpilot.cereal import log
  from opendbc.car.honda.values import insight_gas_offset_enabled

  with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
    raw = stream.read(MAX_BYTES + 1)
  if len(raw) > MAX_BYTES:
    raise ValueError("oversized rlog")
  rows = []
  matched = False
  for e in log.Event.read_multiple_bytes(raw):
    k, t = e.which(), e.logMonoTime * 1e-9
    if k == "initData":
      if e.initData.gitCommit != commit:
        raise ValueError("build mismatch")
      matched = True
    elif k == "carParams":
      if not e.valid or not insight_gas_offset_enabled(e.carParams):
        raise ValueError("profile mismatch")
      profile_ok = True
    elif k == "pandaStates":
      states = e.pandaStates
      ready = e.valid and len(states) == 1 and states[0].hondaInsightGasOffsetSupported and states[0].controlsAllowedLongitudinal
      rows.append((t, "authority", ready and not states[0].safetyRxChecksInvalid and not states[0].heartbeatLost))
    elif k == "carControl":
      c = e.carControl
      pitch = c.orientationNED[1] if len(c.orientationNED) == 3 else math.nan
      rows.append((t, "control", (c.actuators.accel, pitch, c.longActive, c.actuators.longControlState == "pid", e.valid and c.enabled)))
    elif k == "longitudinalPlan":
      rows.append((t, "plan", e.longitudinalPlan.aTarget if e.valid else math.nan))
    elif k == "carState":
      z = e.carState
      valid = e.valid and z.canValid and not (z.standstill or z.gasPressed or z.brakePressed or z.brakeHoldActive or z.parkingBrake or
                                             z.regenBraking or z.espDisabled or z.espActive or z.stockAeb or z.accFaulted or z.canTimeout)
      rows.append((t, "state", (z.vEgo, z.vEgoRaw, z.aEgo, valid)))
    elif k == "can" and e.valid:
      for p in e.can:
        if p.address == 0x158 and p.src == 1:
          rows.append((t, "moving", len(p.dat) == 8 and int.from_bytes(p.dat[:2], "big") > 0))
        elif p.address == 0x1DF and p.src == 129:
          rows.append((t, "echo", bytes(p.dat)))
    elif k == "sendcan" and e.valid:
      for p in e.sendcan:
        if p.address == 0x1DF and p.src == 1 and len(p.dat) == 8:
          rows.append((t, "send", bytes(p.dat)))
  if not matched or not profile_ok:
    raise ValueError("missing profile or build")
  return sorted(rows, key=lambda row: row[0])


def samples(rows):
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


def checkpoint(path, commit):
  if not path.is_file() or path.stat().st_size >= 2**20:
    return {}, Model()
  try:
    data = json.loads(path.read_text())
    if (data["commit"] == commit and isinstance(data["route"], str)
        and all(type(n) is int and n >= 0 for n in [data["event"], data["segment"], *data["counts"].values()])
        and isinstance(data["recent"], list)):
      return data, Model.load(data["model"])
  except (AttributeError, IndexError, KeyError, TypeError, ValueError):
    pass
  return {}, Model()


def process(root: Path, route: str, commit: str, path: Path, offroad, reader=segment):
  if not re.fullmatch(r"[a-f0-9]{8}--[a-f0-9]{10}", route) or not re.fullmatch(r"[a-f0-9]{40}", commit):
    return
  logs = sorted((int(p.name.split("--")[-1]), p) for p in root.glob(route + "--*") if p.name.split("--")[-1].isdigit())
  if not logs or not offroad():
    return
  data, model = checkpoint(path, commit)
  resume = data.get("route") == route
  if not resume:
    model.start_drive()
  recent = deque(data.get("recent", []) if resume else [], maxlen=200)
  obs = Observer(model, recent.append)
  cursor = data["segment"] if resume else -1
  if resume:
    obs.counts.update(data["counts"])
    obs.event = data["event"]
  for n, folder in logs:
    if not offroad():
      return
    if n <= cursor:
      continue
    if (folder / "rlog.lock").exists():
      return
    log_path = folder / "rlog.zst"
    if not log_path.exists():
      continue
    rows = reader(log_path, commit, cursor >= 0)
    if not offroad():
      return
    if n != cursor + 1:
      obs.finish()
      obs.counts["missing_segments"] += n - cursor - 1
    for s in samples(rows):
      obs.observe(s)
    cursor = n
    if n == logs[-1][0]:
      obs.finish()
    save(path, {"commit": commit, "route": route, "segment": n, "event": obs.event, "model": model.dump(), "grid": model.summary(),
                "counts": dict(obs.counts), "recent": list(recent)})


def main():
  from openpilot.common.hardware.hw import Paths
  from openpilot.common.params import Params
  from openpilot.common.swaglog import cloudlog

  os.nice(15)
  params = Params()
  time.sleep(10)  # let loggerd close the last segment
  try:
    process(Path(Paths.log_root()), params.get("CurrentRoute") or "", os.environ.get("GIT_COMMIT", ""),
            Path("/data/insight_brake_shadow/state.json"), lambda: params.get_bool("IsOffroad"))
  except Exception:
    cloudlog.exception("offroad Insight brake analysis skipped")
  while True:
    time.sleep(60)  # manager stops this offroad-only worker on transition
