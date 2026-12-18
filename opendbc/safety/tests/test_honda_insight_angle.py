"""Insight ATM v3 Panda tests, at both stock-ACC and openpilot-longitudinal transmit addresses."""
import unittest

from opendbc.can import CANPacker
from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.values import HondaSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py


class InsightSafety:
  def __init__(self, long, safety=None):
    self.safety = libsafety_py.libsafety if safety is None else safety
    self.packer = CANPacker("honda_insight_ex_2019_can_generated")
    self.base_param = HondaSafetyFlags.BOSCH_LONG if long else 0
    self.steer_bus = 1 if long else 0
    self.counter = 0
    self.configure()

  def configure(self, *, angle=True, row=1):
    param = self.base_param | ((HondaSafetyFlags.MEPS_ANGLE | (row << 13)) if angle else 0)
    self.safety.set_current_safety_param_sp(0)
    assert self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, param) == 0
    self.safety.init_tests()
    self.safety.set_timer(1_000_000)
    self.safety.set_controls_allowed(True)

  def linear(self, target, bus=1, corrupt=False):
    data = bytearray(8)
    data[:2] = target.to_bytes(2, 'big', signed=True)
    data[7] = self.counter << 4
    self.counter = (self.counter + 1) % 4
    data[7] |= honda_checksum(0x6A2, None, data) ^ int(corrupt)
    return self.safety.safety_rx_hook(libsafety_py.make_CANPacket(0x6A2, bus, data))

  def speed(self, speed):
    for _ in range(6):
      addr, data, bus = self.packer.make_can_msg("ENGINE_DATA", 1, {"XMISSION_SPEED": speed * 3.6})
      assert self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, data))

  def command(self, target=0, mode=0x4C, byte3=0, bus=None):
    data = bytearray(target.to_bytes(2, 'big', signed=True) + bytes([mode, byte3, 0]))
    data[-1] = honda_checksum(0xE4, None, data)
    return self.safety.safety_tx_hook(libsafety_py.make_CANPacket(0xE4, self.steer_bus if bus is None else bus, data))


class TestInsightATMStock(unittest.TestCase):
  long = False

  def setUp(self):
    self.car = InsightSafety(self.long)

  def tearDown(self):
    self.assertFalse(self.car.safety.safety_redundancy_fault)

  def test_feedback_freshness_and_reengagement(self):
    car = self.car
    assert car.command(mode=0x0D)
    assert not car.command()
    car.linear(123, bus=0)
    assert not car.command(123)
    assert not car.linear(123, corrupt=True)
    assert not car.command(123)
    assert not car.safety.get_controls_allowed()  # invalid required RX disengages
    assert car.linear(123)
    car.safety.set_controls_allowed(True)
    assert car.command(123)
    car.safety.set_timer(1_050_000)
    assert car.command(124)
    car.safety.set_timer(1_050_001)
    assert not car.command(124)
    for _ in range(6):
      assert car.linear(-123)
    assert not car.command(124)  # restart near the wheel after a rejected frame
    assert car.command(-123)
    car.safety.set_controls_allowed(False)
    assert not car.command()
    assert car.command(mode=0x0D)

  def test_profile_limits_and_jerk(self):
    for speed, limit, step in [(21., 293, 3), (31., 169, 2), (11., 961, 10), (2., 5785, 41)]:
      with self.subTest(speed=speed):
        car = InsightSafety(self.long)
        car.speed(speed)
        assert car.linear(0)
        assert car.command(step)
        assert not car.command(2 * step + 1)
        for sign in [-1, 1]:
          assert car.command(mode=0x0D)
          for _ in range(6):
            assert car.linear(sign * limit)
          assert car.command(sign * limit)
          assert not car.command(sign * (limit + 1))

  def test_steering_protocol_and_rate(self):
    car = self.car
    assert car.linear(0)
    for mode in (0x0C, 0x8C, 0xAC, 0x6C, 0x80):
      assert not car.command(mode=mode)
    assert not car.command(1, mode=0x0D)
    assert not car.command(byte3=1)
    assert not car.command(bus=2)
    assert car.command(mode=0x0D)
    decisions = [bool(car.command()) for _ in range(33)]
    assert decisions == [True] * 32 + [False]

  def test_angle_commands_require_matching_safety_config(self):
    car = self.car
    for angle, row in [(False, 0), (True, 0), (True, 2)]:
      car.configure(angle=angle, row=row)
      car.linear(0)
      assert not car.command()
      assert bool(car.command(mode=0x0D)) == angle

  def test_independent_wheel_reset_and_command_state(self):
    car = self.car
    s = car.safety
    self.assertTrue(car.command(mode=0x0D))
    s.set_timer_step(1)
    self.assertTrue(car.linear(100))
    self.assertTrue(car.command(120))
    for copy in (s.safety_a, s.safety_b):
      self.assertTrue(copy.setup.honda_angle_insight)
      self.assertTrue(copy.state.honda_angle_meas_seen)
      self.assertEqual(copy.state.honda_angle_meas_ts, 1_000_001)
      self.assertFalse(copy.state.honda_angle_from_wheel)
      self.assertEqual(copy.state.desired_angle_last, 120)
      self.assertEqual(copy.state.rt_angle_msgs, 1)
    s.safety_b.state.honda_angle_meas_seen = False
    self.assertTrue(s.safety_a.state.honda_angle_meas_seen)
    car.command(120)
    self.assertTrue(s.safety_redundancy_fault)
    car.configure()
    self.assertFalse(car.command(0))

  def test_unsupported_bus_profile(self):
    for flag in (HondaSafetyFlags.RADARLESS, HondaSafetyFlags.BOSCH_CANFD, 128):
      with self.subTest(flag=flag):
        s = self.car.safety
        param = self.car.base_param | HondaSafetyFlags.MEPS_ANGLE | 0x2000 | flag
        self.assertEqual(s.set_safety_hooks(CarParams.SafetyModel.hondaBosch, param), 0)
        self.assertFalse(s.safety_a.setup.honda_angle_insight)
        self.assertFalse(s.safety_b.setup.honda_angle_insight)
        s.set_controls_allowed(True)
        self.car.linear(0)
        self.assertFalse(self.car.command(0, bus=0))
        self.assertFalse(self.car.command(0, bus=1))

  def test_alternate_brake_preserves_angle_rx(self):
    s = self.car.safety
    param = self.car.base_param | HondaSafetyFlags.MEPS_ANGLE | 0x2000 | HondaSafetyFlags.ALT_BRAKE
    self.assertEqual(s.set_safety_hooks(CarParams.SafetyModel.hondaBosch, param), 0)
    self.assertEqual(s.get_rx_checks_len(), 6)
    self.assertFalse(self.car.linear(0, corrupt=True))
    self.assertFalse(s.safety_rx_hook(libsafety_py.make_CANPacket(0x1BE, 1, b'\x00' * 3)))

  def test_pt_bus_disagrees_with_rx_table(self):
    # Inject a bus configuration fault after enrollment. An RX checksum alone
    # must not let a measurement on the wrong PT bus seed the angle window.
    s = self.car.safety
    s.safety_b.setup.honda_bosch_canfd = True
    self.car.linear(120)
    self.assertTrue(s.safety_a.state.honda_angle_meas_seen)
    self.assertFalse(s.safety_b.state.honda_angle_meas_seen)
    s.safety_tick()
    self.assertTrue(s.safety_redundancy_fault)
    self.car.configure()

  def test_mads_authority(self):
    car = self.car
    self.assertTrue(car.linear(-120))
    car.safety.set_controls_allowed(False)
    car.safety.set_controls_allowed_lateral(True)
    self.assertTrue(car.command(-120))
    car.safety.set_controls_allowed_lateral(False)
    self.assertFalse(car.command(-120))


class TestInsightATMLong(TestInsightATMStock):
  long = True


class TestInsightATMProduction(unittest.TestCase):
  def test_production_atm_has_stock_acc(self):
    safety = libsafety_py.ffi.dlopen(libsafety_py._build_libsafety(release=True))
    car = InsightSafety(False, safety=safety)
    self.assertFalse(car.command(0))
    self.assertTrue(car.linear(-350))
    self.assertTrue(car.command(-350))
    self.assertFalse(car.command(-350, bus=1))
    safety.set_timer(1_050_001)
    self.assertFalse(car.command(-350))
    self.assertFalse(safety.safety_redundancy_fault)
