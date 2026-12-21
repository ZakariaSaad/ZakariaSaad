import pytest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import INSIGHT, eps, startup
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


@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize("speed", [0., 0.2])
@pytest.mark.parametrize("launch_ticks", [6, 45])
@pytest.mark.parametrize("phase", [0, 1])
def test_acc_control_stop_reassertion(tmp_path, monkeypatch, offset, speed, launch_ticks, phase):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=offset)
  ci = CarInterface(cp, sp)
  assert ci.CC.insight_gas_offset == offset
  ci.CC.insight_gas_offset_panda_ready = ci.CC.insight_gas_offset_panda_authority = True
  bus = CanBus(cp).pt
  parser = CANParser(DBC[INSIGHT][Bus.pt], [("ACC_CONTROL", 0)], bus)
  cc = structs.CarControl(enabled=True, longActive=True)

  def tick(state, request, expected, hold, brake, velocity=0., pedal=None):
    cc.actuators.longControlState = state
    cc.actuators.accel = request
    frame = ci.CC.frame
    now = (frame + 1) * 10_000_000
    ci.update([(now, [])])
    cs = ci.CS.out
    cs.canValid, cs.vEgo, cs.standstill = True, velocity, velocity == 0.
    cs.gasPressed, cs.brakePressed = pedal == "gas", pedal == "brake"
    ci.CS.lowspeed_source = velocity * 3.6
    applied, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), now)
    messages = [m for m in frames if m[0] == 0x1df and m[2] == bus]
    assert len(messages) == (frame % 2 == 0)
    if messages:
      parser.update([(now, messages)])
      packed = parser.vl["ACC_CONTROL"]
      assert applied.accel == pytest.approx(expected)
      assert packed["ACCEL_COMMAND"] == pytest.approx(expected, abs=0.00501)
      assert (packed["STANDSTILL"], packed["STANDSTILL_RELEASE"]) == (hold, cc.longActive and not hold)
      assert packed["BRAKE_REQUEST"] == packed["BRAKE_LIGHTS"] == brake
      gas = int.from_bytes(messages[0][1][:2], "big", signed=True)
      assert gas == packed["GAS_COMMAND"]
      if expected > 0.:
        if offset:
          assert gas == max(-128 if velocity and state == "pid" else 0, int(ci.CC.gas + .5) - 128)
        else:
          assert gas > 0
      else:
        assert gas == -30000

  # Start held, then launch. The first genuine launch can still be tagged stopping.
  for _ in range(2 + phase):
    tick("pid", -0.2, -0.2, False, True)
  for _ in range(2):
    tick("stopping", -0.2, -0.2, True, True)
  for i in range(launch_ticks):
    tick("pid" if i else "stopping", 0.319, 0.319, False, False, speed)

  # First 12 packets cover -0.02 through -0.24 on the second send phase.
  # The existing brake ramp must continue from zero, then cross the brake threshold.
  expected = 0.
  for i in range(130):
    if ci.CC.frame % 2 == 0:
      expected -= 0.002
    tick("stopping", -min(0.01 * (i + 1), 0.6), expected, True, expected < -0.12, speed if i < 24 else 0.)

  for _ in range(2):
    tick("stopping", 0.319, 0.319, False, False)
  for _ in range(2):
    tick("stopping", 0., 0., True, False)
  cc.longActive = False
  for pedal in ("gas", "brake", None):
    cc.enabled = pedal is not None
    for _ in range(2):
      tick("off", 0.319, 0., False, False, speed, pedal)


@pytest.fixture
def handoff(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  ci = CarInterface(*startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True))
  ci.update([])
  ci.CC.insight_gas_offset_panda_ready = ci.CC.insight_gas_offset_panda_authority = True
  ci.CS.lowspeed_source = 5.
  cs = ci.CS.out
  cs.canValid, cs.standstill, cs.vEgo = True, False, 1.5
  cs.cruiseState.speed = 25.
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = "pid"
  cc.actuators.accel = 2.

  def step():
    _, messages = ci.apply(cc.as_reader(), structs.CarControlSP(), ci.CC.frame * 10_000_000)
    return next((int.from_bytes(data[:2], "big", signed=True) for addr, data, bus in messages if addr == 0x1df and bus == 1), None)

  yield ci.CC, cc, cs, step
  ci.CC.finish_gas_learning()


@pytest.mark.parametrize('odd_release', [False, True])
def test_driver_launch_handoff(handoff, odd_release):
  controller, cc, cs, step = handoff
  cc.longActive, cs.gasPressed, cs.aEgo = False, True, 1.5
  for i in range(50):
    assert step() == -30000 and controller.accel == 0.
    if i == 49 and odd_release:
      cs.gasPressed = False
    assert step() is None
    assert controller.brake_pid.i == 0. and controller.bosch_last_gas == 0.
  cs.gasPressed, cc.longActive = False, True
  for i in range(80):
    word = step()
    if i < 3:
      assert word == [-68, -8, 52][i]
    assert controller.accel == pytest.approx(min(2., .52 + .02 * i))
    assert not controller.insight_braking
    assert step() is None


@pytest.mark.parametrize('interrupt', ['brake', 'disengage', 'invalid', 'authority', 'stop', 'negative_request'])
def test_driver_launch_cannot_leave_brake_demand(handoff, interrupt):
  controller, cc, cs, step = handoff
  cc.longActive, cs.gasPressed, cs.aEgo = False, True, 1.5
  for _ in range(60):
    step()
  cs.gasPressed, cc.longActive = False, True
  cs.aEgo = 0.
  assert controller.override_reduction > 0.
  cs.brakePressed = interrupt == 'brake'
  cc.enabled = interrupt != 'disengage'
  cs.canValid = interrupt != 'invalid'
  controller.insight_gas_offset_panda_authority = interrupt != 'authority'
  if interrupt in ('stop', 'negative_request'):
    cc.actuators.accel = -.5
    if interrupt == 'stop':
      cc.actuators.longControlState = 'stopping'
  assert step() == -30000
  assert controller.override_reduction == 0.
  if interrupt == 'negative_request':
    assert controller.accel == pytest.approx(-.51) and controller.insight_braking
  elif interrupt == 'stop':
    assert controller.accel == pytest.approx(-.002)
  else:
    assert controller.accel == 0. and controller.brake_pid.i == 0.


@pytest.mark.parametrize("pedal", ["gasPressed", "brakePressed"])
def test_override_between_sends_restarts_ramp(handoff, pedal):
  controller, cc, cs, step = handoff
  cs.vEgo = 12.
  for _ in range(50):
    step()
  assert step() > 600
  setattr(cs, pedal, True)
  assert step() is None and controller.bosch_last_gas == 0.
  setattr(cs, pedal, False)
  assert step() == -68


def test_stopping_with_positive_bias(handoff):
  controller, cc, cs, step = handoff
  controller.gasalpha = .35
  cs.standstill, cs.vEgo = True, 0.
  cc.actuators.longControlState = 'stopping'
  cc.actuators.accel = -1.
  for _ in range(250):
    assert step() == -30000
    assert controller.bosch_last_gas == 0.
    step()
  assert controller.insight_braking
