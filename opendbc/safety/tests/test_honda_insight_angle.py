"""Insight ATM v3 Panda tests, at both stock-ACC and openpilot-longitudinal transmit addresses."""
import pytest

from opendbc.can import CANPacker
from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.values import HondaSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py


class InsightSafety:
  def __init__(self, long):
    self.safety = libsafety_py.libsafety
    self.packer = CANPacker("honda_insight_ex_2019_can_generated")
    self.base_param = HondaSafetyFlags.BOSCH_LONG if long else 0
    self.steer_bus = 1 if long else 0
    self.counter = 0
    self.configure()

  def configure(self, *, angle=True, row=1):
    param = self.base_param | ((HondaSafetyFlags.MEPS_ANGLE | (row << 13)) if angle else 0)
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


@pytest.fixture(params=[False, True], ids=["stock-acc", "openpilot-long"])
def car(request):
  return InsightSafety(request.param)


def test_feedback_freshness_and_reengagement(car):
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


@pytest.mark.parametrize(("speed", "limit", "step"), [(21., 293, 3), (31., 169, 2), (11., 961, 10), (2., 5785, 41)])
def test_profile_limits_and_jerk(car, speed, limit, step):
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


def test_steering_protocol_and_rate(car):
  assert car.linear(0)
  for mode in (0x0C, 0x8C, 0xAC, 0x6C, 0x80):
    assert not car.command(mode=mode)
  assert not car.command(1, mode=0x0D)
  assert not car.command(byte3=1)
  assert not car.command(bus=2)
  assert car.command(mode=0x0D)
  decisions = [bool(car.command()) for _ in range(33)]
  assert decisions == [True] * 32 + [False]


def test_angle_commands_require_matching_safety_config(car):
  for angle, row in [(False, 0), (True, 0), (True, 2)]:
    car.configure(angle=angle, row=row)
    car.linear(0)
    assert not car.command()
    assert bool(car.command(mode=0x0D)) == angle
