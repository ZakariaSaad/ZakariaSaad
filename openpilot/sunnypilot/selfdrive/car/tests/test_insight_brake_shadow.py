import json
import math
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import zstandard

from openpilot.sunnypilot.selfdrive.car import insight_brake_logs as brake_logs
from openpilot.sunnypilot.selfdrive.car.insight_brake_logs import Shadow, complete_prefix, follow, ordered, restore, samples, save
from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import MAX_AGE, MEMORY, Model, Observer, Sample, cell


def point(i, **kwargs):
  t = i / 50
  v = 1.16 - .2 * t
  return Sample(t, v, v, -.2, .01, -.34, -.8, -30000, True, False, True, True, True, True, -.3)._replace(**kwargs)


def frames(i):
  t = i / 50
  p = point(i)
  wire = bytes.fromhex("8ad000f614000000")
  return [(t, "authority", True), (t, "moving", True), (t, "plan", p.plan), (t, "control", (p.cc, p.pitch, True, True, True)),
          (t, "state", (p.v, p.raw, p.a, True)), (t+.001, "send", wire), (t+.004, "echo", wire)]


class TestInsightBrakeShadow(unittest.TestCase):
  def test_delayed_motion_and_event_voting(self):
    out = []
    m = Model()
    m.start_drive()
    obs = Observer(m, out.append)
    for i in range(32):
      obs.observe(point(i))
    assert obs.pending and not out
    for i in range(32, 115):
      obs.observe(point(i, br=i != 53))
    assert out and all(p["weight"] == 0 and math.isclose(p["measured"], -.2) for p in out)
    self.assertAlmostEqual(out[0]["tracking_error"], .1)
    assert not m.cells
    for i in range(115, 180):
      obs.observe(point(i, br=False))
    assert obs.counts["events"] == 1
    assert all(len(v) == 1 for v in m.cells.values())
    # A later event can use the completed event. The original command never changes.
    for i in range(80):
      obs.observe(point(i, t=(i+180)/50))
    obs.finish()
    assert obs.counts["events"] == 2
    assert out[-1]["predicted"] > out[-1]["baseline"]
    assert all(p["command"] == -.8 and p["request"] == -.34 for p in out)

  def test_exclusions(self):
    for changes in [
      {"cmd": -3.5}, {"cmd": .1}, {"plan": 0.}, {"plan": math.nan}, {"cc": 0.}, {"gas": -128}, {"gas": 0},
      {"valid": False}, {"active": False}, {"pid": False}, {"rel": False}, {"br": False}, {"st": True},
      {"v": .2, "raw": .2}, {"raw": 0.}, {"v": 3., "raw": 3.}, {"pitch": .05}, {"a": -3.}, {"t": math.inf},
    ]:
      with self.subTest(changes=changes):
        obs = Observer(Model())
        for i in range(100):
          obs.observe(point(i, **changes))
        obs.finish()
        assert not obs.model.cells and not obs.counts["scored"]

  def test_interruptions_and_transients(self):
    for change in ({"valid": False}, {"raw": 0.}, {"br": False}, {"pitch": .019}, {"cmd": -1.3}, {"t": 3.}):
      obs = Observer(Model())
      for i in range(35):
        obs.observe(point(i, **(change if i == 23 else {})))
      obs.finish()
      assert not obs.counts["scored"]
      assert obs.counts["interrupted"] or obs.counts["transition"]

  def test_memory_support_outliers_age_and_fade(self):
    m = Model()
    for _ in range(4):
      m.start_drive()
      for _ in range(10):
        for speed in (1., 2., 2.4, 2.65):
          m.update(cell(speed, .8), [.2])
    key = cell(1., .8)
    before = m.predict(1., -.8)
    assert len(m.cells[key]) == MEMORY and before.events == MEMORY and before.drives == 4
    assert 0 < m.predict(2.4, -.8).weight < before.weight < 1
    assert m.predict(2.65, -.8).weight == 0
    m.update(key, [1000.])
    assert m.cells[key][-1][1] == 1.
    assert m.predict(1., -.8).weight < before.weight
    assert Model.load(json.loads(json.dumps(m.dump()))).predict(1., -.8) == m.predict(1., -.8)
    for _ in range(MAX_AGE):
      m.start_drive()
    assert m.predict(1., -.8).weight == 0
    with self.assertRaises(ValueError):
      Model.load(dict(m.dump(), cells={key: [[m.drive, math.nan]]}))

  def test_echo_and_freshness_required(self):
    rows = frames(0)
    s, = samples(rows)
    assert s.valid and s.br and s.rel and not s.st and s.cmd == -.8 and s.gas == -30000
    assert not next(samples(rows[:-1])).valid
    assert not next(samples(rows[:-1] + [(.005, "echo", bytes(8))])).valid
    assert not next(samples(rows[:-1] + [(.024, "echo", rows[-1][-1])])).valid
    assert not next(samples(rows[1:])).valid
    assert not next(samples(rows[:5] + frames(100)[5:])).valid
    assert not next(samples(rows[:4] + [(0, "moving", False)] + rows[4:])).valid
    assert not next(samples(rows[:5] + [(0, "authority", False)] + rows[5:])).valid

  def test_later_drive_sees_earlier_drive(self):
    m = Model()
    for drive in (1, 2):
      m.start_drive()
      out = []
      obs = Observer(m, out.append)
      for i in range(100):
        obs.observe(point(i))
      obs.finish()
      assert all(row["drives"] == drive - 1 for row in out)
      if drive == 2:
        assert all(row["weight"] > 0 for row in out)
      m = Model.load(json.loads(json.dumps(m.dump())))

  def test_map_and_brake_log_records(self):
    m = Model()
    m.start_drive()
    out = []
    s = Shadow(m, out.append)
    for i in range(155):
      s.observe(point(i, br=i < 90))
    assert [r["kind"] for r in out] == ["snapshot", "brake"]
    assert out[0]["grid"] == {} and out[1]["windows"] == s.observer.counts["scored"]
    self.assertAlmostEqual(out[1]["means"]["tracking_error"], .1)
    assert out[1]["means"]["prediction_error"] > 0
    assert out[1]["grid"] == m.summary()
    s.snapshot(29.999)
    assert len(out) == 2
    s.snapshot(30.)
    assert len(out) == 3 and out[-1]["grid"] == m.summary()
    assert json.loads(json.dumps(out, allow_nan=False)) == out

  def test_log_and_storage_failures_do_not_stop_observations(self):
    def unavailable(*args):
      raise OSError

    m = Model()
    m.start_drive()
    s = Shadow(m, unavailable, unavailable)
    for i in range(160):
      s.observe(point(i, br=i < 90))
    assert s.observer.counts["log_failure"] == 2
    assert s.observer.counts["save_failure"] == 1 and m.cells
    out = []
    s.send = out.append
    s.snapshot(31.)
    assert out[0]["grid"] == m.summary()

  def test_checkpoint_is_scoped_and_resumes(self):
    tmp_path = Path(self.enterContext(TemporaryDirectory()))
    path = tmp_path / "state.json"
    model, _ = restore(path, "v1", "first")
    assert model.drive == 1
    model.update("1,2", [.4])
    save(path, {"commit": "v1", "route": "first", "time": 8., "model": model.dump()})
    same, cursor = restore(path, "v1", "first")
    assert same.dump() == model.dump() and cursor == 8.
    later, cursor = restore(path, "v1", "later")
    assert later.drive == 2 and later.cells == model.cells and cursor == -math.inf
    assert not restore(path, "v2", "later")[0].cells
    malformed = json.dumps({"commit": "v1", "route": "first", "time": 10**400, "model": model.dump()})
    for data in ("{", "[" * 2000, malformed, " " * 2**20):
      with self.subTest(size=len(data)):
        path.write_text(data)
        empty, cursor = restore(path, "v1", "first")
        assert not empty.cells and empty.drive == 1 and cursor == -math.inf

  def test_failed_checkpoint_preserves_last_complete_state(self):
    path = Path(self.enterContext(TemporaryDirectory())) / "state.json"
    save(path, {"drive": 1})
    with patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
      save(path, {"drive": 2})
    assert json.loads(path.read_text()) == {"drive": 1}
    save(path, {"drive": 3})
    assert json.loads(path.read_text()) == {"drive": 3}

  def test_disordered_segment_does_not_end_observation(self):
    root = Path(self.enterContext(TemporaryDirectory()))
    route = "12345678--1234567890"
    for number in range(2):
      folder = root / f"{route}--{number}"
      folder.mkdir()
      (folder / "rlog.zst").touch()

    def segment(source, commit, profile_ok):
      if not profile_ok:
        yield from [(t, "state", (1., 1., 0., True)) for t in (1., 2.1, .5)]
      else:
        yield 61., "state", (1., 1., 0., True)

    reports = []
    with patch.object(brake_logs, "readings", segment):
      ticks = iter((True, True, False))
      follow(root, route, "a"*40, root / "state.json", reports.append, lambda: next(ticks))
    assert [row["t"] for row in reports] == [1., 61.]
    assert reports[1]["counts"]["disordered_segments"] == 1

  def test_framing_across_arbitrary_splits(self):
    msg = struct.pack("<IIII", 1, 2, 1, 0) + bytes(24)
    for i in range(len(msg)):
      assert complete_prefix(msg[:i]) == 0 and complete_prefix(msg + msg[:i]) == len(msg)
    with self.assertRaises(ValueError):
      complete_prefix(bytes.fromhex("ffffffff00000000"))
    with self.assertRaises(ValueError):
      complete_prefix(bytes.fromhex("00000000ffffffff"))

  def test_bounded_reordering(self):
    rows = [(t, "state", True) for t in (1., 1.4, .97, 2.1)]
    assert list(ordered(rows)) == sorted(rows)
    with self.assertRaises(ValueError):
      list(ordered(rows + [(0., "state", False)]))

  def test_growing_rlog(self):
    tmp_path = Path(self.enterContext(TemporaryDirectory()))
    from openpilot.cereal import log
    from opendbc.car.honda.values import HondaFlags, HondaSafetyFlags

    commit, route = "b"*40, "12345678--1234567890"
    folder = tmp_path / (route + "--0")
    folder.mkdir()
    lock = folder / "rlog.lock"
    lock.touch()
    log_path = folder / "rlog.zst"
    state_path = tmp_path / "state.json"
    cp = {"brand": "honda", "carFingerprint": "HONDA_INSIGHT", "flags": int(HondaFlags.BOSCH),
          "openpilotLongitudinalControl": True, "pcmCruise": False,
          "safetyConfigs": [{"safetyModel": "hondaBosch", "safetyParam": int(HondaSafetyFlags.BOSCH_LONG | HondaSafetyFlags.INSIGHT_GAS_OFFSET)}]}

    def record(t, **payload):
      return log.Event.new_message(logMonoTime=int(t*1e9), valid=True, **payload).to_bytes()

    def traffic(i):
      p = point(i)
      t = 1. + p.t
      wire = bytes.fromhex("8ad000f614000000" if i < 90 else "8ad000f610000000")
      yield record(t, pandaStates=[{"hondaInsightGasOffsetSupported": True, "controlsAllowedLongitudinal": True}])
      yield record(t, can=[{"address": 0x158, "src": 1, "dat": bytes.fromhex("0120000000000000")}])
      yield record(t, carControl={"enabled": True, "longActive": True, "orientationNED": [0., 0., 0.],
                                  "actuators": {"accel": p.cc, "longControlState": "pid"}})
      yield record(t, longitudinalPlan={"aTarget": p.plan})
      yield record(t, carState={"vEgo": p.v, "vEgoRaw": p.raw, "aEgo": p.a, "canValid": True})
      yield record(t+.001, sendcan=[{"address": 0x1df, "src": 1, "dat": wire}])
      yield record(t+.004, can=[{"address": 0x1df, "src": 129, "dat": wire}])

    first = record(0, initData={"gitCommit": commit}) + record(.1, carParams=cp)
    first += record(.2, logMessage=json.dumps({"msg": {"event": "insightBrakeShadow"}}))
    first += b"".join(row for i in range(65) for row in traffic(i))
    last = b"".join(row for i in range(65, 190) for row in traffic(i))
    encoder = zstandard.ZstdCompressor().compressobj()
    log_path.write_bytes(encoder.compress(first) + encoder.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK))
    reports = []
    running = True

    def append_or_end(_):
      nonlocal running
      if lock.exists():
        assert len(reports) == 1 and reports[0]["kind"] == "snapshot"
        with log_path.open("ab") as f:
          f.write(encoder.compress(last) + encoder.flush())
        lock.unlink()
      else:
        running = False

    self.enterContext(patch.object(brake_logs.time, "sleep", append_or_end))
    follow(tmp_path, route, commit, state_path, reports.append, lambda: running)
    assert [r["kind"] for r in reports] == ["snapshot", "brake"]
    assert reports[1]["grid"] == restore(state_path, commit, route)[0].summary()
    running = True
    with self.assertRaisesRegex(ValueError, "build mismatch"):
      follow(tmp_path, route, "c"*40, state_path, reports.append, lambda: running)

    cp["openpilotLongitudinalControl"] = False
    log_path.write_bytes(zstandard.ZstdCompressor().compress(record(0, initData={"gitCommit": commit}) + record(.1, carParams=cp)))
    running = True
    with self.assertRaisesRegex(ValueError, "profile mismatch"):
      follow(tmp_path, route, commit, state_path, reports.append, lambda: running)
    assert len(reports) == 2
