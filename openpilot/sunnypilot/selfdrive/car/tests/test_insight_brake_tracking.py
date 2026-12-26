import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from openpilot.sunnypilot.selfdrive.car.insight_brake_logs import Shadow, restore, samples, save
from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import MAX_AGE, MEMORY, Model, Sample


def moving(i, speed=1., **changes):
  return Sample(i * .02, speed, speed, 0., .01, -.2, -.55, -30000, False, False, True, True, True,
                True, -.2, False, False, -.2, .4, True)._replace(**changes)


def holding(i, speed=0., **changes):
  return moving(i, speed, plan=.005, model_accel=.005, stop=True, model_stop=True, st=True,
                rel=False, pid=False, valid=False, projected=.02)._replace(**changes)


def at_send(*extra):
  wire = bytes.fromhex("8ad000f608000000")
  rows = [(1., "model", (True, .005, .02)), (1.003, "authority", True), (1.004, "plan", .01),
          (1.004, "intent", (True, 1.)), (1.005, "control", (-.6, .01, True, False, True, True)),
          (1.006, "state", (0., 0., 0., False, True)), *extra,
          (1.012, "send", wire), (1.015, "echo", wire)]
  return next(samples(rows))


class TestTracking(unittest.TestCase):
  def setUp(self):
    self.records = []
    self.model = Model()
    self.model.start_drive()
    self.shadow = Shadow(self.model, self.records.append)

  def logs(self, kind):
    return [row for row in self.records if row["kind"] == kind]

  def test_monitor_accepts_zero_and_stopping_without_weakening_brake_gate(self):
    s = at_send()
    assert s.monitor_valid and not s.valid and not s.br and s.st and s.model_stop and s.stop
    assert not at_send((1.007, "authority", False)).monitor_valid
    assert not at_send((1.007, "control", (-.6, .01, False, False, True, True))).monitor_valid
    assert not at_send((1.007, "state", (0., 0., 0., False, False))).monitor_valid
    assert not at_send((1.007, "model", (True, math.nan, .02))).monitor_valid

  def test_requires_the_actual_plan_source_and_rejects_reversal(self):
    for source in (.2, .999, 1.008):
      assert not at_send((1.004, "intent", (True, source))).monitor_valid
    s = at_send((1.007, "model", (True, .009, .5)))
    assert s.monitor_valid and s.projected == .02
    assert not at_send((1.007, "model", (False, .009, .5))).monitor_valid

  def test_roll_with_positive_instantaneous_accel(self):
    for i in range(31):
      self.shadow.observe(holding(i, i * .007))
    self.shadow.finish()
    row, = self.logs("roll")
    assert row["mode"] == "stop_off" and row["plan"] > 0. and row["correction"] < 0.
    assert row["t"] <= .32 and row["speed"] < .22
    assert self.model.context["stop_off"] == [(1, 1.)]
    assert not self.model.cells and not self.logs("brake")
    json.dumps(self.records, allow_nan=False)

  def test_stop_with_brake_is_measured_separately(self):
    for i in range(1000):
      self.shadow.observe(holding(i, br=True))
    self.shadow.finish()
    assert self.model.context["stop_on"] == [(1, 0.)] and not self.logs("roll")

  def test_interrupted_roll_cannot_be_evicted_by_long_hold(self):
    for i in range(225):
      self.shadow.observe(holding(i, .0075*i if i < 21 else 0., monitor_valid=i != 21))
    self.shadow.finish()
    assert len(self.logs("roll")) == 1 and self.model.context["stop_off"] == [(1, 1.)]

  def test_disagreement_one_speed_launch_and_missing_data(self):
    for kw in ({"raw": 0.}, {"model_stop": False}, {"stop": False}, {"active": False}, {"monitor_valid": False},
               {"projected": math.nan}, {"model_accel": math.inf}, {"pitch": .2}, {"st": False}, {"rel": True}):
      for i in range(30):
        self.shadow.observe(holding(i, .007*i, **kw))
    assert not self.logs("roll")

  def test_no_bridging_clock_and_sample_gaps(self):
    for invalid in ({"t": math.nan}, {"monitor_valid": False}, {"t": .7}, {"t": .1}, {"model_stop": False}):
      for i in range(25):
        self.shadow.observe(holding(i, .007*i, **(invalid if i == 12 else {})))
    assert not self.logs("roll")

  def test_short_term_rise_recovery_and_launch_reset(self):
    for i in range(55):
      self.shadow.observe(moving(i))
    first, last = self.logs("tracking")[0], self.logs("tracking")[-1]
    assert .54 < first["t"] < .60 and -.20 < last["correction"] < first["correction"] < 0.
    for i in range(55, 86):
      self.shadow.observe(moving(i, 1.-.009*(i-55)))
    assert self.logs("tracking")[-1]["correction"] == 0.
    self.shadow.observe(moving(86, plan=.1, model_accel=.1))
    assert self.shadow.tracking.bias == 0.

  def test_separate_offset_coast_and_prior_support(self):
    for j, gas in enumerate((-30000, -64, 52)):
      for i in range(95):
        self.shadow.observe(moving(i + j*95, gas=gas))
    self.shadow.finish()
    keys = self.model.context_summary()
    assert len(keys) == 2 and {key.split("_")[0] for key in keys} == {"offset", "coast"}
    assert not self.model.cells
    new = Model.load(json.loads(json.dumps(self.model.dump())))
    new.start_drive()
    later = Shadow(new, self.records.append)
    for i in range(55):
      later.observe(moving(i))
    p = self.logs("tracking")[-1]
    assert p["prior_events"] == p["prior_drives"] == 1
    self.assertAlmostEqual(p["prior"], .2)

  def test_onset_and_reapplication_are_separate(self):
    for i in range(90):
      br = 15 <= i < 33 or 55 <= i
      v = 2. - .01 * (min(max(i-15, 0), 18) + max(i-55, 0))
      self.shadow.observe(moving(i, v, br=br))
    self.shadow.finish()
    for key in ("delay_onset", "delay_reapply"):
      assert .1 <= self.model.context_summary()[key]["median"] < .14

  def test_timeout_is_not_a_delay_measurement(self):
    for i in range(80):
      self.shadow.observe(moving(i, br=i >= 15))
    self.shadow.finish()
    assert self.shadow.tracking.counts["delay_unresolved"] == 1
    assert "delay_onset" not in self.model.context

  def test_observations_cannot_change_recorded_commands(self):
    records = []
    for i in range(40):
      t = i*.02
      v = .007*i
      # 0x1DF with STANDSTILL, no brake request and no gas.
      wire = bytes.fromhex("8ad000f608000000")
      records.extend([(t, "model", (True, .005, .01)), (t, "plan", .005), (t, "intent", (True, t)),
                      (t, "authority", True), (t, "moving", v > 0.), (t, "control", (-.6, .01, True, False, True, True)),
                      (t, "state", (v, v, .35, v > 0., True)), (t+.001, "send", wire), (t+.004, "echo", wire)])
    untouched = tuple(records)
    for sample in samples(records):
      assert self.shadow.observe(sample) is None
    self.shadow.finish()
    assert tuple(records) == untouched and len(self.logs("roll")) == 1
    for i, (t, kind, _) in enumerate(records):
      if kind == "echo":
        records[i] = t, kind, bytes(8)
    assert all(not s.monitor_valid for s in samples(records))

  def test_checkpoint_round_trip_and_independent_build(self):
    root = Path(self.enterContext(TemporaryDirectory()))
    path = root / "state.json"

    def persist(m, t):
      save(path, {"commit": "v1", "route": "a", "time": t, "model": m.dump()})

    sh = Shadow(self.model, self.records.append, persist)
    for i in range(105):
      sh.observe(holding(i, .007*i) if i < 42 else holding(i, active=False))
    same, cursor = restore(path, "v1", "a")
    assert cursor > 1. and same.context == {"stop_off": [(1, 1.)]}
    later, _ = restore(path, "v1", "b")
    assert later.drive == 2 and later.context == same.context
    assert not restore(path, "v2", "b")[0].context

  def test_no_inference_above_range_and_fade(self):
    for n, v in enumerate((1.8, 2.5, 2.65, 5.)):
      for i in range(60):
        self.shadow.observe(moving(100*n+i, v))
    logged = self.logs("tracking")
    assert {p["speed"] for p in logged} == {1.8, 2.5}
    self.assertAlmostEqual(logged[-1]["estimate"] / logged[len(logged)//2-1]["estimate"], .25)

  def test_forecast_alone_cannot_create_a_stop(self):
    for i in range(50):
      self.shadow.observe(moving(i, .007*i, plan=.15, model_accel=.15, projected=0.))
    self.shadow.finish()
    assert not self.logs("roll") and not self.logs("tracking") and not self.model.context

  def test_context_bounds_and_bad_checkpoints(self):
    for _ in range(MEMORY+5):
      self.model.update_context("stop_on", 0.)
    assert len(self.model.context["stop_on"]) == MEMORY
    for k, v in (("stop_on", .4), ("oops", 1.), ("delay_onset", -1.), ("coast_1", math.nan), ("offset_1", 2.)):
      with self.assertRaises(ValueError):
        Model.load(dict(self.model.dump(), context={k: [[1, v]]}))
    for _ in range(MAX_AGE):
      self.model.start_drive()
    assert not self.model.context_summary()

  def test_failures_are_local(self):
    def fail(*args):
      raise OSError
    s = Shadow(self.model, fail, fail)
    for i in range(40):
      assert s.observe(holding(i, i*.007)) is None
    s.finish()
    assert s.observer.counts["log_failure"] == 3
    assert s.observer.counts["save_failure"] == 1
    assert self.model.context["stop_off"] == [(1, 1.)]
