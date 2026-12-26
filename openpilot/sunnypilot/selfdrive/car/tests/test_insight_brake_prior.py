import json
import math
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from openpilot.sunnypilot.selfdrive.car.insight_brake_logs import save
from openpilot.sunnypilot.selfdrive.car.insight_brake_prior import load_brake_prior
from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import MAX_AGE, MPH, SPEED, Model

COMMIT = "a" * 40
ROUTE = "00000001--aaaaaaaaaa"
NEXT = "00000002--bbbbbbbbbb"


class TestInsightBrakePrior(unittest.TestCase):
  def setUp(self):
    self.path = Path(self.enterContext(TemporaryDirectory())) / "state.json"
    self.model = Model()
    for values in ((.25, .35), (.28,)):
      self.model.start_drive()
      for x in values:
        self.model.update("5,3", [x])

  def checkpoint(self, **changes):
    state = {"commit": COMMIT, "route": ROUTE, "time": 123., "model": self.model.dump()}
    save(self.path, state | changes)

  def load(self, route=ROUTE):
    return load_brake_prior(COMMIT, route, self.path)

  def test_worker_checkpoint_and_age(self):
    self.checkpoint()
    raw = self.path.read_bytes()
    old = self.load()
    new = self.load(NEXT)
    early = self.load("")
    assert old and new and early and self.path.read_bytes() == raw
    self.path.unlink()
    pred = self.model.predict(SPEED[5], -.8)
    self.assertAlmostEqual(old(SPEED[5], -.8), pred.predicted - pred.baseline)
    self.model.start_drive()
    pred = self.model.predict(SPEED[5], -.8)
    self.assertAlmostEqual(new(SPEED[5], -.8), pred.predicted - pred.baseline)
    assert 0 < early(SPEED[5], -.8) == new(SPEED[5], -.8) < old(SPEED[5], -.8)
    assert isinstance(new.grid, tuple) and all(isinstance(row, tuple) for row in new.grid)

  def test_bilinear_fade_matches_shadow(self):
    for i in (8, 9):
      for j in (3, 4):
        self.model.cells[f"{i},{j}"] = [(1, .1 * j), (1, .35), (2, .05 * i)]
    self.checkpoint()
    prior = self.load()
    assert prior
    for v in (2.25, 2.5, 2.649):
      pred = self.model.predict(v, -.95)
      self.assertAlmostEqual(prior(v, -.95), pred.predicted - pred.baseline)

  def test_support_required_for_each_cell_and_nearest(self):
    self.model.cells["5,4"] = [(1, 1.), (2, 1.)]
    self.model.cells["6,3"] = [(1, 1.)] * 10
    self.checkpoint()
    prior = self.load()
    assert prior
    center = prior(SPEED[5], -.8)
    self.assertAlmostEqual(prior(SPEED[5], -.85), center * .75)
    self.assertAlmostEqual(prior(2.25 * MPH, -.8), center * .75)
    assert prior(SPEED[5], -.95) == prior(2.75 * MPH, -.8) == 0.
    del self.model.cells["5,3"]
    self.checkpoint()
    assert self.load() is None

  def test_cap_domain_and_sign(self):
    for i in (2, 5, 9):
      for j, x in ((2, -1.), (3, 1.), (7, 1.)):
        self.model.cells[f"{i},{j}"] = [(1, x), (2, x), (2, x)]
    self.checkpoint()
    prior = self.load()
    assert prior
    assert prior(MPH, -.8) == prior(SPEED[5], -2.) == .16
    assert prior(SPEED[5], -.6) == 0.
    for v in (.99 * MPH, 2.65, math.nan, math.inf):
      assert prior(v, -.8) == 0.
    for command in (-2.01, -.19, .8, math.nan, -math.inf):
      assert prior(SPEED[5], command) == 0.

  def test_expiry_removes_support(self):
    self.model.drive = MAX_AGE
    self.checkpoint()
    assert self.load() and self.load(NEXT) is None and self.load("") is None

  def test_malformed_or_mismatched_state(self):
    self.checkpoint()
    assert self.load("invalid") is None
    for commit in ("", "a", "b" * 40):
      assert load_brake_prior(commit, ROUTE, self.path) is None
    for changes in ({"route": ""}, {"time": True}, {"time": -1}, {"time": 10**400},
                    {"model": []}, {"model": self.model.dump() | {"version": True}}):
      self.checkpoint(**changes)
      assert self.load() is None
    for rows in ([(0, .1)], [(3, .2)], [(1, 2.)], [(1, True)], [(1, .5)] * 33, [(2, .2), (1, .3)], [None], {}):
      self.checkpoint(model=self.model.dump() | {"cells": self.model.cells | {"4,3": rows}})
      assert self.load() is None
    self.checkpoint()
    state = json.loads(self.path.read_bytes())
    for raw in (b"[", b"[" * 2000, b"\xff", b'{"commit":"x",' + self.path.read_bytes()[1:], json.dumps(state | {"time": math.inf}).encode(),
                self.path.read_bytes() + b" " * (128 * 1024)):
      self.path.write_bytes(raw)
      assert self.load() is None

  def test_missing_nonregular_and_stale(self):
    assert self.load() is None
    os.mkfifo(self.path)
    assert self.load() is None
    self.path.unlink()
    self.checkpoint()
    link = self.path.with_suffix(".link")
    link.symlink_to(self.path)
    assert load_brake_prior(COMMIT, ROUTE, link) is None
    for days in (-31, 1):
      stamp = time.time_ns() + days * 86400 * 10**9
      os.utime(self.path, ns=(stamp, stamp))
      assert self.load() is None
