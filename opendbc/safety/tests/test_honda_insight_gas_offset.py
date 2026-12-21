import unittest
from functools import reduce
from operator import xor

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
    return self.transmit(addr, bus, data[:length])

  def transmit(self, addr, bus, data):
    pkt = libsafety_py.make_CANPacket(addr, bus, data)
    wire = libsafety_py.ffi.buffer(pkt, 6 + len(data))
    pkt.checksum = reduce(xor, bytes(wire))
    accepted = self.safety.safety_tx_hook(pkt)
    self.sent = bytes(pkt.data[0:len(data)])
    assert reduce(xor, bytes(wire)) == 0
    if not accepted:
      assert self.sent == data
    return bool(accepted)


class TestInsightGasOffset(unittest.TestCase):
  def tearDown(self):
    self.assertFalse(libsafety_py.libsafety.safety_redundancy_fault)

  def test_enrolled_signed_range_and_baseline_fallback(self):
    for profile in [0, ANGLE]:
      with self.subTest(profile=profile):
        p = InsightPolicy(OFFSET | LONG | profile)
        assert p.safety.get_current_safety_param() == OFFSET | LONG | profile
        assert not p.tx(-1)
        p.engage()
        for raw_gas in range(-128, 0):
          assert p.tx(raw_gas)
        for raw_gas in (-30000, 0, 1, 127, 128, 1472, 1600, 2000):
          assert p.tx(raw_gas)
        for raw_gas in (-32768, -30128, -29999, -129, 2001, 2200, 2201, 32767):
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

  def test_mode_boundaries_and_rx_driven_overrides(self):
    for profile in [0, ANGLE]:
      with self.subTest(profile=profile):
        p = InsightPolicy(OFFSET | LONG | profile)
        p.engage(with_pedals=False)
        assert not p.tx(-1)  # Missing pedal observation at startup, before first safety_tick.
        p.rx("POWERTRAIN_DATA", BRAKE_PRESSED=0, PEDAL_GAS=0)
        assert p.tx(-1)
        p.rx("ENGINE_DATA", XMISSION_SPEED=0)
        assert p.tx(-1)
        assert p.sent[:2] == bytes(2)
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

  def test_coast_race_with_motion_or_late_pedal_rx(self):
    for profile in [0, ANGLE]:
      with self.subTest(profile=profile):
        p = InsightPolicy(OFFSET | LONG | profile)
        p.engage()
        # The offset signal shares GAS_COMMAND's signed field. Deliver RX
        # after the host packs the command, as can happen on the live bus.
        for _ in range(4):
          addr, data, bus = p.packer.make_can_msg("ACC_CONTROL", 1, {
            "INSIGHT_GAS_COMMAND_OFFSET": 88, "ACCEL_COMMAND": -.10, "STANDSTILL_RELEASE": 1, "CONTROL_ON": 5,
          })
          assert int.from_bytes(data[:2], "big", signed=True) == -40
          assert p.transmit(addr, bus, data) and p.sent == data
          p.rx("ENGINE_DATA", XMISSION_SPEED=0)
          assert p.transmit(addr, bus, data)
          assert p.sent[:7] == bytes(2) + data[2:7]
          assert p.sent[7] >> 4 == data[7] >> 4
          assert p.sent[7] & 15 == honda_checksum(addr, None, p.sent)
          p.rx("ENGINE_DATA", XMISSION_SPEED=18)
          assert p.transmit(addr, bus, data) and p.sent == data

        p.safety.set_timer(200_000)
        assert p.transmit(addr, bus, data) and p.sent == data
        p.safety.set_timer(200_001)
        p.rx("ENGINE_DATA", XMISSION_SPEED=18)
        assert p.transmit(addr, bus, data) and p.sent[:7] == bytes(2) + data[2:7]
        p.rx("POWERTRAIN_DATA", BRAKE_PRESSED=0, PEDAL_GAS=0)
        assert p.transmit(addr, bus, data) and p.sent == data
        p.safety.set_timer(300_002)
        p.rx("POWERTRAIN_DATA", BRAKE_PRESSED=0, PEDAL_GAS=0)
        assert p.transmit(addr, bus, data) and p.sent[:7] == bytes(2) + data[2:7]
        p.rx("ENGINE_DATA", XMISSION_SPEED=18)
        assert p.transmit(addr, bus, data) and p.sent == data

  def test_no_repair_of_invalid_coast(self):
    p = InsightPolicy(OFFSET | LONG | ANGLE)
    p.engage()
    assert p.tx(-128)
    corrupt = p.sent[:-1] + bytes([p.sent[-1] ^ 1])
    assert not p.transmit(0x1DF, 1, corrupt)
    p.rx("ENGINE_DATA", XMISSION_SPEED=0)
    assert not p.transmit(0x1DF, 1, corrupt)
    for invalid in ({"CONTROL_ON": 0}, {"STANDSTILL": 1}, {"STANDSTILL_RELEASE": 0}, {"BRAKE_REQUEST": 1},
                    {"BRAKE_LIGHTS": 1}, {"AEB_STATUS": 1}, {"AEB_PREPARE": 1}, {"AEB_BRAKING": 1},
                    {"ACCEL_COMMAND": -3.51}, {"ACCEL_COMMAND": 2.01}):
      assert not p.tx(-128, **invalid)
    assert not p.tx(-129)
    assert p.tx(-30000, ACCEL_COMMAND=-1., BRAKE_REQUEST=1, BRAKE_LIGHTS=1)
    assert p.sent[:2] == (-30000).to_bytes(2, "big", signed=True)
    assert p.sent[4] & 4 and p.sent[7] & 64
    p.rx("POWERTRAIN_DATA", BRAKE_PRESSED=1)
    assert not p.tx(-128)

  def test_coast_disagreement_blocks_transmission(self):
    for copy in ("safety_a", "safety_b"):
      with self.subTest(copy=copy):
        p = InsightPolicy(OFFSET | LONG | ANGLE)
        p.engage()
        # Both would approve a frame, but only one wants to clamp.
        getattr(p.safety, copy).state.vehicle_moving = False
        assert not p.tx(-40)
        assert p.safety.safety_redundancy_fault
        p.configure(OFFSET | LONG | ANGLE)
        p.engage(speed=0)
        getattr(p.safety, copy).state.relay_malfunction = True
        assert not p.tx(-40)
        assert p.safety.safety_redundancy_fault
        p.configure(OFFSET | LONG | ANGLE)

  def test_non_enrolled_bosch_long(self):
    cases = (
      LONG, LONG | ANGLE, LONG | OFFSET | HondaSafetyFlags.ALT_BRAKE,
      LONG | OFFSET | HondaSafetyFlags.NIDEC_ALT, LONG | OFFSET | HondaSafetyFlags.MEPS_ANGLE,
      LONG | OFFSET | 0x4000, LONG | OFFSET | 0x200, LONG | OFFSET | 0x2000,
    )
    for param in cases:
      with self.subTest(param=param):
        p = InsightPolicy(param)
        assert p.safety.get_current_safety_param() == int(param) & ~int(OFFSET)
        p.engage()
        assert not p.tx(-1)
        assert p.tx(-30000)

  def test_conflicting_or_unknown_sp_config(self):
    for param_sp in [1, 2, 4, 0x8000]:
      with self.subTest(param_sp=param_sp):
        p = InsightPolicy(LONG | OFFSET | ANGLE, param_sp=param_sp)
        assert p.safety.get_current_safety_param() == LONG | ANGLE
        p.engage()
        assert not p.tx(-1)
        assert p.tx(-30000)

  def test_bad_rx_disallows_signed_gas(self):
    for damage in ["checksum", "repeat"]:
      with self.subTest(damage=damage):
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

  def test_stock_and_other_bus_configurations(self):
    cases = (
      0, ANGLE, OFFSET, ANGLE | OFFSET, LONG | OFFSET | HondaSafetyFlags.RADARLESS,
      LONG | OFFSET | HondaSafetyFlags.BOSCH_CANFD,
    )
    for param in cases:
      with self.subTest(param=param):
        p = InsightPolicy(param)
        assert p.safety.get_current_safety_param() == int(param) & ~int(OFFSET)
        assert not p.tx(-1, bus=1)
        assert not p.tx(-1, bus=0)

  def test_effective_config_after_rejected_sp_write_and_reconfiguration(self):
    p = InsightPolicy(LONG | OFFSET | ANGLE)
    assert p.safety.get_current_safety_param() == LONG | OFFSET | ANGLE
    p.configure(LONG | OFFSET | ANGLE, param_sp=4)
    assert p.safety.get_current_safety_param() == LONG | ANGLE
    p.configure(LONG | OFFSET | ANGLE)
    assert p.safety.get_current_safety_param() == LONG | OFFSET | ANGLE

  def test_production_build_without_bosch_long_cannot_enroll(self):
    library = libsafety_py._build_libsafety(release=True)
    p = InsightPolicy(OFFSET | LONG, safety=libsafety_py.ffi.dlopen(library))
    assert p.safety.get_current_safety_param() == LONG
    assert not p.tx(-128)
    assert not p.tx(-1)
    assert not p.tx(1)
    assert not p.tx(-30000)

  def test_redundant_enrollment_and_motion(self):
    p = InsightPolicy(OFFSET | LONG | ANGLE)
    s = p.safety
    s.set_timer_step(1)
    p.engage()
    self.assertTrue(p.tx(-128))
    for copy in (s.safety_a, s.safety_b):
      self.assertTrue(copy.setup.honda_insight_gas_offset)
      self.assertTrue(copy.state.vehicle_moving)
      self.assertEqual(copy.setup.current_safety_param, OFFSET | LONG | ANGLE)
    s.safety_tick()
    self.assertFalse(s.safety_redundancy_fault)
    s.safety_b.setup.honda_insight_gas_offset = False
    self.assertTrue(s.safety_a.setup.honda_insight_gas_offset)
    self.assertFalse(p.tx(-128))
    self.assertTrue(s.safety_redundancy_fault)
    p.configure(OFFSET | LONG | ANGLE)
    self.assertFalse(p.tx(-128))

  def test_readiness_requires_all_current_rx(self):
    p = InsightPolicy(OFFSET | LONG | ANGLE)
    p.engage()
    p.safety.set_timer(1_100_000)
    self.assertTrue(p.tx(-1))
    self.assertEqual(p.sent[:2], bytes(2))
    p.safety.set_timer(1_100_001)
    self.assertFalse(p.tx(-1))
    p.safety.safety_tick()
    p.engage()
    self.assertFalse(p.tx(-1))
    p.safety.safety_tick()
    self.assertTrue(p.tx(-1))
    p.rx("SCM_FEEDBACK", MAIN_ON=0)
    self.assertFalse(p.tx(-1))
    self.assertFalse(p.tx(0))
    self.assertTrue(p.tx(-30000))

  def test_independent_rx_and_regen_veto(self):
    # Inject one fault in B while both copies still have controls and fresh pedal samples.
    for fault in ("lagging", "regen_braking"):
      with self.subTest(fault=fault):
        p = InsightPolicy(OFFSET | LONG | ANGLE)
        p.engage()
        self.assertTrue(p.tx(-1))
        s = p.safety
        if fault == "lagging":
          s.safety_b.state.rx_status[0].lagging = True
        else:
          s.safety_b.state.regen_braking = True
        self.assertFalse(p.tx(-1))
        self.assertTrue(s.safety_redundancy_fault)
        p.configure(OFFSET | LONG | ANGLE)
