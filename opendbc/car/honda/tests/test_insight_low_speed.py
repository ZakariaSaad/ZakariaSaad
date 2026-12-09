import pytest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.test_insight_atm import INSIGHT, eps, startup
from opendbc.car.honda.values import DBC


@pytest.mark.parametrize("active,accel", [(True, -1.5), (True, 0.0), (True, 0.0005), (True, 0.001), (False, -1.5)])
def test_zero_speed_uses_previous_control(active, accel, tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True)
  ci = CarInterface(cp, sp)
  reference_filter = ci.CarState(cp, sp)
  packer = CANPacker(DBC[INSIGHT][Bus.pt])
  bus = CanBus(cp).pt

  def measure(tick, speed_kph):
    frames = [
      packer.make_can_msg("ENGINE_DATA", bus, {"XMISSION_SPEED": speed_kph}),
      packer.make_can_msg("WHEEL_SPEEDS", bus, {f"WHEEL_SPEED_{w}": speed_kph for w in ("FL", "FR", "RL", "RR")}),
    ]
    return ci.update([(tick * 10_000_000, frames)])[0]

  assert (ci.CS.long_active, ci.CS.plan_accel, ci.CS.v_ego_prev) == (False, 0.0, 0.0)
  assert measure(1, 0.0).standstill
  reference_filter.update_speed_kf(0.0)
  before_snap = measure(2, 1.8)
  assert not before_snap.standstill
  previous = before_snap.vEgoRaw
  assert previous > 0.4
  reference_filter.update_speed_kf(previous)
  command = structs.CarControl(enabled=active, longActive=active)
  command.actuators.accel = accel
  ci.apply(command.as_reader(), structs.CarControlSP(), 20_000_000)

  for tick in range(3, 43):
    state = measure(tick, 0.0)
    assert state.vEgoRaw == 0.0
    previous = max(previous + accel * DT_CTRL, 0.0) if active and accel < 1e-3 else 0.0
    assert ci.CS.v_ego_prev == pytest.approx(previous)
    assert (state.vEgo, state.aEgo) == pytest.approx(reference_filter.update_speed_kf(previous))
    assert state.standstill == (previous < 1e-5)
    assert (ci.CS.atm_yaw.stopped_frames > 0) == state.standstill
    ci.apply(command.as_reader(), structs.CarControlSP(), tick * 10_000_000)

  assert state.standstill == (not active or accel < 0.0 or accel >= 1e-3)


def test_acc_control_stop_flags_follow_final_accel(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True)
  ci = CarInterface(cp, sp)
  bus = CanBus(cp).pt
  parser = CANParser(DBC[INSIGHT][Bus.pt], [("ACC_CONTROL", 0)], bus)
  cc = structs.CarControl(enabled=True, longActive=True)

  def send(long_state, requested, expected_accel, flags):
    cc.actuators.longControlState = long_state
    cc.actuators.accel = requested
    for _ in range(2):  # Controller updates at 100 Hz, ACC_CONTROL at 50 Hz.
      now = (ci.CC.frame + 1) * 10_000_000
      ci.update([(now, [])])
      applied, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), now)
      messages = [m for m in frames if m[0] == 0x1df and m[2] == bus]
      if messages:
        assert len(messages) == 1
        parser.update([(now, messages)])
        packed = parser.vl["ACC_CONTROL"]
        assert applied.accel == pytest.approx(expected_accel)
        assert packed["ACCEL_COMMAND"] == pytest.approx(expected_accel, abs=0.00501)
        assert (packed["STANDSTILL"], packed["STANDSTILL_RELEASE"]) == flags
        return
    pytest.fail("missing Insight ACC_CONTROL")

  send("pid", 0.03125, 0.03125, (0, 1))
  # The stopping ramp keeps the adjusted acceleration positive after the request goes negative.
  for step in range(1, 18):
    final = 0.03125 - step * 0.002
    send("stopping", -0.125, final, (0, 1) if final > 0.0 else (1, 0))
  send("stopping", 0.0, 0.0, (1, 0))
  send("stopping", 0.125, 0.125, (0, 1))
  cc.longActive = False
  send("off", 0.0, 0.0, (0, 0))
