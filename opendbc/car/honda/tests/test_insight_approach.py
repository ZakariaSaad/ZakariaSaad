import math
import os
import tempfile
import unittest
from unittest.mock import patch

from opendbc.car import structs
from opendbc.car.honda.insight_approach import InsightApproach
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup


class TestInsightApproach(unittest.TestCase):
  def setUp(self):
    root = tempfile.TemporaryDirectory()
    self.addCleanup(root.cleanup)
    env = patch.dict(os.environ, {"PARAMS_ROOT": root.name})
    env.start()
    self.addCleanup(env.stop)
    # Keep background parameter writes out of the temporary test directory.
    writer = patch("opendbc.car.honda.carcontroller.HondaParamWriter", autospec=True)
    writer.start()
    self.addCleanup(writer.stop)

  @staticmethod
  def car(offset=True):
    cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=int(offset), HondaLiveLearningGas="1")
    ci = CarInterface(cp, sp)
    ci.CC.insight_gas_offset_panda_ready = ci.CC.insight_gas_offset_panda_authority = True
    ci.CS.out, ci.CS.out_sp = ci.CS.update(ci.can_parsers)
    return ci

  @staticmethod
  def tick(ci, v=1.1, raw=None, accel=-.72, stop=False, plan=-.44, age=0, lead_age=0, **flags):
    now = 1_000_000_000 + ci.CC.frame * 10_000_000
    cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
    cc.actuators.longControlState = "stopping" if stop else "pid"
    cc.actuators.accel = accel
    if plan is not None:
      ctx = cc.init("insightApproach")
      ctx.aTarget, ctx.planMonoTime = plan, now - age
      ctx.dRel, ctx.vLead, ctx.leadMonoTime = 5., 0., now - lead_age
    s = ci.CS.out
    s.vEgo, s.aEgo = v, -.18
    s.vEgoRaw = v if raw is None else raw
    s.standstill = s.vEgoRaw == 0.
    ci.CS.lowspeed_source = s.vEgoRaw * 3.6
    s.canValid = True
    for key, value in flags.items():
      setattr(s, key, value)
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), now)
    for addr, data, bus in frames:
      if addr == 0x1df and bus == 1:
        a = (int.from_bytes(data[3:5], "big", signed=True) >> 5) * .01
        return a, int.from_bytes(data[:2], "big", signed=True), bool(data[4] & 4), bool(data[4] & 8), bool(data[4] & 16)
    return None

  def test_opt_in_and_context(self):
    for args in (dict(plan=None), dict(age=150_000_001), dict(age=-1), dict(plan=math.nan), dict(raw=.5),
                 dict(v=2.66), dict(regenBraking=True), dict(espActive=True), dict(canTimeout=True), dict(accel=.4)):
      with self.subTest(args=args):
        ci = self.car()
        self.tick(ci, **args)
        self.assertIsNone(ci.CC.approach)
    ci = self.car(offset=False)
    self.tick(ci)
    self.assertIsNone(ci.CC.approach)
    ci = self.car()
    self.tick(ci, age=150_000_000, lead_age=190_000_000)
    self.assertIsInstance(ci.CC.approach, InsightApproach)

  def test_override_between_sends(self):
    for flag in ("gasPressed", "brakePressed", "stockAeb", "brakeHoldActive", "parkingBrake"):
      with self.subTest(flag=flag):
        ci = self.car()
        self.assertEqual(self.tick(ci)[1:], (-30000, True, False, True))
        first = ci.CC.approach
        self.assertIsNotNone(first)
        self.assertIsNone(self.tick(ci, **{flag: True}))
        self.assertIsNone(ci.CC.approach)
        self.assertFalse(ci.CC.insight_braking)
        self.tick(ci, **{flag: False})
        self.assertIsNot(ci.CC.approach, first)

  def test_authority_loss(self):
    ci = self.car()
    self.tick(ci)
    ci.CC.insight_gas_offset_panda_authority = False
    self.tick(ci)
    self.assertIsNone(ci.CC.approach)
    self.assertEqual(self.tick(ci)[1], -30000)
    ci.CC.insight_gas_offset_panda_ready = False
    self.tick(ci)
    self.assertIsNone(self.tick(ci))

  def test_stop_floor_hold_and_restart(self):
    ci = self.car()
    onset = self.tick(ci, v=.32, accel=-.5, stop=True, plan=-.8)
    self.assertEqual(onset[1:], (-30000, True, True, False))
    self.assertLessEqual(onset[0], -.79)
    holding = []
    for _ in range(80):
      msg = self.tick(ci, v=-.012, raw=0., accel=-1.4, stop=True)
      self.assertIsNotNone(ci.CC.approach)
      if msg:
        self.assertEqual(msg[1:], (-30000, True, True, False))
        holding.append(msg[0])
    self.assertEqual(holding, sorted(holding, reverse=True))
    self.assertAlmostEqual(holding[-1], -1.4, places=2)
    self.tick(ci, accel=.3)
    self.assertIsNone(ci.CC.approach)
    self.assertEqual(self.tick(ci, accel=.3)[2:], (False, False, True))

  def test_coast_and_reapplication(self):
    ci = self.car()
    for _ in range(24):
      msg = self.tick(ci, accel=-.08, plan=-.08)
      if msg:
        self.assertFalse(msg[2])
    for _ in range(65):
      msg = self.tick(ci, accel=-.8, plan=-.8)
      if msg:
        self.assertTrue(-3.5 <= msg[0] <= -.79)
        self.assertEqual(msg[1:], (-30000, True, False, True))
    for _ in range(4):
      self.tick(ci, v=3., accel=.2)
    self.assertIsNone(ci.CC.approach)
