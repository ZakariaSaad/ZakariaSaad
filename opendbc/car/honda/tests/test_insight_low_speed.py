import pytest

from opendbc.can import CANPacker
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
