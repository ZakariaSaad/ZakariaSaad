import math

import pytest

from opendbc.car import structs
from opendbc.car.honda.insight_brake import MAX_CORRECTION, MAX_SPEED, STOP_STEP, InsightBrake
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup


def sample():
  state = structs.CarState(canValid=True, vEgo=.45, vEgoRaw=.45, aEgo=-.15)
  command = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  command.actuators.longControlState = 'pid'
  command.actuators.accel = -.5
  return InsightBrake(.25), state, command


def settled():
  brake, state, command = sample()
  for i in range(50):
    brake.update(2*i, state, command.actuators, -.8, True)
  assert brake.extra == pytest.approx(MAX_CORRECTION)
  return brake, state, command


@pytest.mark.parametrize('field,value', [
  ('canValid', False), ('gasPressed', True), ('brakePressed', True), ('stockAeb', True),
  ('brakeHoldActive', True), ('parkingBrake', True), ('standstill', True), ('canTimeout', True),
  ('accFaulted', True), ('regenBraking', True), ('espActive', True), ('espDisabled', True),
  ('vEgo', MAX_SPEED), ('vEgoRaw', MAX_SPEED), ('vEgoRaw', 0.), ('vEgo', .18), ('vEgoRaw', .75),
  ('vEgo', math.nan), ('vEgoRaw', math.nan), ('aEgo', math.inf),
])
def test_disallow(field, value):
  brake, state, cc = settled()
  setattr(state, field, value)
  assert not brake.eligible(state, cc.actuators, cc.orientationNED, True, 1.62)
  assert brake.update(100, state, cc.actuators, -.75, False) == -.75
  assert brake.extra == 0 and not brake.history and brake.output is None


def test_limits_delay_and_direction():
  brake, state, cc = sample()
  a = cc.actuators
  assert brake.eligible(state, a, cc.orientationNED, True, 1.62)
  for orient, authority, speed in [([], True, 1.62), ([0., .04, 0.], True, 1.62), ([0., math.nan, 0.], True, 1.62),
                                   (cc.orientationNED, False, 1.62), (cc.orientationNED, True, 0.), (cc.orientationNED, True, 3.6*MAX_SPEED)]:
    assert not brake.eligible(state, a, orient, authority, speed)
  for i in range(13):
    assert brake.update(2*i, state, a, -.8, True) == -.8
  assert brake.update(26, state, a, -.8, True) == pytest.approx(-.8)  # below the one-count deadband
  assert brake.extra == pytest.approx(.003)
  assert brake.update(30, state, a, -.8, True) == -.8  # skipped packet
  for i in range(16, 65):
    brake.update(2*i, state, a, -.8, True)
  assert brake.extra == pytest.approx(.08)
  state.aEgo = -.55
  assert brake.update(130, state, a, -.8, True) == -.8
  state.aEgo = -.15
  assert brake.update(132, state, a, -.8, True) == -.8
  a.accel = -.15
  assert brake.update(134, state, a, -.20, True) == -.20
  assert brake.extra == 0.
  assert brake.update(136, state, a, -3.5, True) == -3.5 and brake.output is None


@pytest.mark.parametrize('demand,base,limit', [(-.5, -.54, .02), (-.2, -.52, .04), (-.5, -2.49, .01), (-1.5, -3.48, .02)])
def test_integral_and_request_budget(demand, base, limit):
  brake, state, cc = sample()
  state.aEgo = 0.
  cc.actuators.accel = demand
  for i in range(60):
    result = brake.update(2*i, state, cc.actuators, base, True)
    assert max(-3.5, demand - 2., base - limit) - 1e-6 <= result <= demand
  assert brake.extra == pytest.approx(limit, abs=1e-6)


def test_only_trim_existing_correction():
  brake, state, cc = sample()
  state.vEgoRaw = state.vEgo = .9
  a = cc.actuators
  assert brake.update(0, state, a, -.6, True) == -.6
  assert brake.update(2, state, a, -.609, True) == pytest.approx(-.6)
  assert brake.update(4, state, a, -.55, True) == -.55
  a.accel = -.7
  assert brake.update(6, state, a, a.accel, True) == a.accel


@pytest.mark.parametrize('overtracking', [False, True])
def test_stop_cannot_build_effort(overtracking):
  brake, state, cc = settled()
  cc.actuators.longControlState = 'stopping'
  if overtracking:
    state.aEgo = -.9
  for i in range(1, 43):
    base = -.8 - i * STOP_STEP
    result = brake.update(98+2*i, state, cc.actuators, base, True)
    assert result == pytest.approx(base if overtracking else min(base, -.88))
    assert not brake.history
  assert brake.extra == 0.


@pytest.mark.parametrize('offset', [False, True])
@pytest.mark.parametrize('interrupt', ['brake', 'gas', 'can', 'speed', 'stop', 'authority'])
def test_intervening_tick_and_wire(tmp_path, monkeypatch, offset, interrupt):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path))
  ci = CarInterface(*startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=offset))
  ci.update([])
  ctrl = ci.CC
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  _, state, cc = sample()
  ci.CS.out = state
  ci.CS.lowspeed_source = 1.62
  ctrl.gasalpha = 0.

  def tick():
    frame = ctrl.frame
    applied, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), frame * 10_000_000)
    data = [d for address, d, bus in frames if address == 0x1df and bus == 1]
    if frame % 2:
      assert not data
      return
    assert len(data) == 1
    msg = data[0]
    assert int.from_bytes(msg[:2], 'big', signed=True) == -30000
    assert msg[4] & 0x1c == 0x14 and msg[7] & 0x40
    assert ((int.from_bytes(msg[3:5], 'big', signed=True) >> 5) * .01) == pytest.approx(applied.accel, abs=.00501)

  for _ in range(101):
    tick()
  assert ctrl.insight_brake.extra == pytest.approx(MAX_CORRECTION)
  if interrupt == 'brake':
    state.brakePressed = True
  elif interrupt == 'gas':
    state.gasPressed = True
  elif interrupt == 'can':
    state.canValid = False
  elif interrupt == 'speed':
    ci.CS.lowspeed_source = 3.6 * MAX_SPEED
  elif interrupt == 'stop':
    cc.actuators.longControlState = 'stopping'
  elif offset:
    ctrl.insight_gas_offset_panda_authority = False
  else:
    cc.longActive = False
  tick()
  state.brakePressed = state.gasPressed = False
  state.canValid = cc.longActive = ctrl.insight_gas_offset_panda_authority = True
  cc.actuators.longControlState = 'pid'
  ci.CS.lowspeed_source = 1.62
  tick()
  assert ctrl.insight_brake.extra == 0. and len(ctrl.insight_brake.history) == 1


def test_exit_and_reentry_have_no_memory():
  brake, state, cc = settled()
  a = cc.actuators
  for frame in range(100, 500, 2):
    state.vEgo = state.vEgoRaw = MAX_SPEED + .5
    allowed = brake.eligible(state, a, cc.orientationNED, True, 3.6*state.vEgoRaw)
    assert not allowed
    assert brake.update(frame, state, a, -.8, allowed) == -.8
  state.vEgo = state.vEgoRaw = .45
  assert brake.update(500, state, a, -.8, True) == -.8
  assert brake.extra == 0. and len(brake.history) == 1


def test_rising_request_cannot_supply_its_own_history():
  brake, state, cc = sample()
  state.aEgo = -.25
  for i in range(13):
    cc.actuators.accel = -.25
    brake.update(2*i, state, cc.actuators, -.35, True)
  cc.actuators.accel = -1.
  for i in range(13, 26):
    brake.update(2*i, state, cc.actuators, -1.2, True)
    assert brake.extra == 0.
  brake.update(52, state, cc.actuators, -1.2, True)
  assert brake.extra == pytest.approx(.003)


@pytest.mark.parametrize('demand', [-2., -.05, 0., .2, math.nan, math.inf, -math.inf])
def test_pid_demand_outside_calibration(demand):
  brake, state, cc = sample()
  cc.actuators.accel = demand
  assert not brake.eligible(state, cc.actuators, cc.orientationNED, True, 1.62)
