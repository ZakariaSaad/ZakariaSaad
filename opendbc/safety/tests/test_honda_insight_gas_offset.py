import pytest

from opendbc.can import CANPacker
from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.values import HondaSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py


OFFSET = HondaSafetyFlags.INSIGHT_GAS_OFFSET
LONG = HondaSafetyFlags.BOSCH_LONG
ANGLE = HondaSafetyFlags.MEPS_ANGLE | 0x2000


class InsightPolicy:
  """Exercise the real safety hooks using ordinary Insight RX messages for every authority transition."""
  def __init__(self, param, safety=None, param_sp=0):
    self.safety = libsafety_py.libsafety if safety is None else safety
    self.packer = CANPacker("honda_insight_ex_2019_can_generated")
    self.configure(param, param_sp)

  def configure(self, param, param_sp=0):
    # pandad sets the SP param first, while the Panda is still in a non-car safety mode.
    self.safety.set_current_safety_param_sp(param_sp)
    assert self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, int(param)) == 0
    self.safety.init_tests()
    self.safety.set_timer(100_000)

  def rx(self, name, **values):
    addr, data, bus = self.packer.make_can_msg(name, 1, values)
    assert self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, data))

  def engage(self, *, speed=18, with_pedals=True):
    self.rx("SCM_FEEDBACK", MAIN_ON=1)
    if with_pedals:
      self.rx("POWERTRAIN_DATA", BRAKE_PRESSED=0, PEDAL_GAS=0)
    self.rx("ENGINE_DATA", XMISSION_SPEED=speed)
    self.rx("EPS_LINEAR_ANGLE", LINEAR_ANGLE=0)
    self.rx("SCM_BUTTONS", CRUISE_BUTTONS=3)
    self.rx("SCM_BUTTONS", CRUISE_BUTTONS=0)
    assert self.safety.get_controls_allowed()

  def tx(self, raw_gas, *, bus=1, addr=0x1DF, length=8, **signals):
    values = {"CONTROL_ON": 5, "STANDSTILL_RELEASE": 1, **signals}
    _, data, _ = self.packer.make_can_msg("ACC_CONTROL", bus, values)
    data = bytearray(data)
    # Set the on-wire signed word independently of all GAS_COMMAND DBC conversion.
    data[:2] = raw_gas.to_bytes(2, "big", signed=True)
    data[-1] &= 0xF0
    data[-1] |= honda_checksum(addr, None, data)
    return bool(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, data[:length])))


@pytest.mark.parametrize("profile", [0, ANGLE])
def test_enrolled_signed_range_and_baseline_fallback(profile):
  p = InsightPolicy(OFFSET | LONG | profile)
  assert p.safety.get_current_safety_param() == OFFSET | LONG | profile
  assert not p.tx(-1)
  p.engage()
  for raw_gas in range(-128, 0):
    assert p.tx(raw_gas)
  for raw_gas in (-30000, 0, 1, 127, 128, 1472, 1600, 2200):
    assert p.tx(raw_gas)
  for raw_gas in (-32768, -30128, -29999, -129, 2201, 32767):
    assert not p.tx(raw_gas)

  for changed in ({"STANDSTILL": 1}, {"STANDSTILL_RELEASE": 0}, {"BRAKE_REQUEST": 1}, {"BRAKE_LIGHTS": 1},
                  {"CONTROL_ON": 0}, {"CONTROL_ON": 1}, {"CONTROL_ON": 4}, {"CONTROL_ON": 7}):
    assert not p.tx(-1, **changed)
    assert p.tx(10, **changed)  # Original nonnegative gas remains valid under the original rules.
    assert p.tx(-30000, **changed)
  for address in (0x1DE, 0x1E0):
    assert not p.tx(-1, addr=address)
  for bus in (0, 2):
    assert not p.tx(-1, bus=bus)
  for length in (4, 6, 7):
    assert not p.tx(-1, length=length)

  for signal in ("AEB_STATUS", "AEB_PREPARE", "AEB_BRAKING"):
    assert not p.tx(-1, **{signal: 1})
    assert not p.tx(-30000, **{signal: 1})
  for accel, allowed in [(-3.51, False), (-3.5, True), (2., True), (2.01, False)]:
    assert p.tx(-1, ACCEL_COMMAND=accel) == allowed


@pytest.mark.parametrize("profile", [0, ANGLE])
def test_mode_boundaries_and_rx_driven_overrides(profile):
  p = InsightPolicy(OFFSET | LONG | profile)
  p.engage(with_pedals=False)
  assert not p.tx(-1)  # Missing pedal observation at startup, before first safety_tick.
  p.rx("POWERTRAIN_DATA", BRAKE_PRESSED=0, PEDAL_GAS=0)
  assert p.tx(-1)
  p.rx("ENGINE_DATA", XMISSION_SPEED=0)
  assert not p.tx(-1)
  assert p.tx(0)
  p.rx("ENGINE_DATA", XMISSION_SPEED=18)
  assert p.tx(-1)
  for pedal in ({"BRAKE_PRESSED": 1}, {"PEDAL_GAS": 1}):
    p.rx("POWERTRAIN_DATA", **pedal)
    assert not p.tx(-1)
    assert p.tx(-30000)
    p.engage()
    assert p.tx(-1)

  p.rx("SCM_BUTTONS", CRUISE_BUTTONS=2)
  assert not p.tx(-1)
  assert not p.tx(1)
  assert p.tx(-30000)
  p.engage()
  p.safety.set_timer(1_101_000)
  assert not p.tx(-128)  # Stale inputs, even if the periodic safety_tick is pending.
  p.safety.safety_tick()
  assert not p.tx(-1)
  p.engage()
  p.safety.safety_tick()
  assert p.tx(-1)

  # Original relay check still prohibits output after observing ACC_CONTROL on the destination bus.
  assert p.safety.safety_rx_hook(libsafety_py.make_CANPacket(0x1DF, 1, bytes(8)))
  assert not p.tx(-1)
  assert not p.tx(-30000)
  p.configure(OFFSET | LONG | profile)
  assert not p.tx(-1)  # No permission or motion is inherited across a Panda safety restart.
  p.engage()
  assert p.tx(-1)
  p.configure(LONG | profile)
  p.engage()
  assert not p.tx(-1)
  assert p.tx(-30000)


@pytest.mark.parametrize("param", [LONG, LONG | ANGLE, LONG | OFFSET | HondaSafetyFlags.ALT_BRAKE,
                                   LONG | OFFSET | HondaSafetyFlags.NIDEC_ALT, LONG | OFFSET | HondaSafetyFlags.MEPS_ANGLE,
                                   LONG | OFFSET | 0x4000, LONG | OFFSET | 0x200, LONG | OFFSET | 0x2000])
def test_non_enrolled_bosch_long(param):
  p = InsightPolicy(param)
  assert p.safety.get_current_safety_param() == int(param) & ~int(OFFSET)
  p.engage()
  assert not p.tx(-1)
  assert p.tx(-30000)


@pytest.mark.parametrize("param_sp", [1, 2, 4, 0x8000])
def test_conflicting_or_unknown_sp_config(param_sp):
  p = InsightPolicy(LONG | OFFSET | ANGLE, param_sp=param_sp)
  assert p.safety.get_current_safety_param() == LONG | ANGLE
  p.engage()
  assert not p.tx(-1)
  assert p.tx(-30000)


@pytest.mark.parametrize("damage", ["checksum", "repeat"])
def test_bad_rx_disallows_signed_gas(damage):
  p = InsightPolicy(LONG | OFFSET)
  p.engage()
  assert p.tx(-1)
  addr, data, bus = p.packer.make_can_msg("POWERTRAIN_DATA", 1, {})
  if damage == "checksum":
    packet = libsafety_py.make_CANPacket(addr, bus, data[:-1] + bytes([data[-1] ^ 1]))
    assert not p.safety.safety_rx_hook(packet)
  else:
    packet = libsafety_py.make_CANPacket(addr, bus, data)
    assert p.safety.safety_rx_hook(packet)
    for _ in range(4):
      assert p.safety.safety_rx_hook(packet)
    assert not p.safety.safety_rx_hook(packet)
  assert not p.tx(-1)
  assert p.tx(-30000)


@pytest.mark.parametrize("param", [0, ANGLE, OFFSET, ANGLE | OFFSET, LONG | OFFSET | HondaSafetyFlags.RADARLESS,
                                   LONG | OFFSET | HondaSafetyFlags.BOSCH_CANFD])
def test_stock_and_other_bus_configurations(param):
  p = InsightPolicy(param)
  assert p.safety.get_current_safety_param() == int(param) & ~int(OFFSET)
  assert not p.tx(-1, bus=1)
  assert not p.tx(-1, bus=0)


def test_effective_config_after_rejected_sp_write_and_reconfiguration():
  p = InsightPolicy(LONG | OFFSET | ANGLE)
  assert p.safety.get_current_safety_param() == LONG | OFFSET | ANGLE
  p.configure(LONG | OFFSET | ANGLE, param_sp=4)
  assert p.safety.get_current_safety_param() == LONG | ANGLE
  p.configure(LONG | OFFSET | ANGLE)
  assert p.safety.get_current_safety_param() == LONG | OFFSET | ANGLE


def test_production_build_without_bosch_long_cannot_enroll():
  library = libsafety_py._build_libsafety(release=True)
  p = InsightPolicy(OFFSET | LONG, safety=libsafety_py.ffi.dlopen(library))
  assert p.safety.get_current_safety_param() == LONG
  assert not p.tx(-128)
  assert not p.tx(-1)
  assert not p.tx(1)
  assert not p.tx(-30000)  # Bosch stock ACC owns the transport in this build.
