import math

import pytest

from opendbc.car import structs
from opendbc.car.honda.insight_brake import MAX_CORRECTION, MAX_SPEED, SETTLE_PACKETS, STOP_STEP, InsightBrake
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
  for i in range(90):
    brake.update(2*i, state, command.actuators, -.85, True)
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
  assert brake.update(180, state, cc.actuators, -.75, False) == -.75
  assert brake.extra == 0 and not brake.history and brake.output is None


def test_limits_delay_and_direction():
  brake, state, cc = sample()
  a = cc.actuators
  assert brake.eligible(state, a, cc.orientationNED, True, 1.62)
  for orient, authority, speed in [([], True, 1.62), ([0., .04, 0.], True, 1.62), ([0., math.nan, 0.], True, 1.62),
                                   (cc.orientationNED, False, 1.62), (cc.orientationNED, True, 0.), (cc.orientationNED, True, 3.6*MAX_SPEED)]:
    assert not brake.eligible(state, a, orient, authority, speed)
  for i in range(SETTLE_PACKETS):
    assert brake.update(2*i, state, a, -.85, True) == -.85
    assert brake.extra == 0.
  brake.update(2*SETTLE_PACKETS, state, a, -.85, True)
  assert brake.extra == pytest.approx(.003)
  assert brake.update(2*SETTLE_PACKETS + 4, state, a, -.85, True) == -.85  # skipped packet
  assert brake.extra == 0.
  for i in range(SETTLE_PACKETS + 3, 120):
    old = brake.extra
    brake.update(2*i, state, a, -.85, True)
    assert brake.extra <= old + .0030001
  assert brake.extra == pytest.approx(MAX_CORRECTION)
  state.aEgo = -.55
  assert brake.update(240, state, a, -.85, True) == -.85
  state.aEgo = -.15
  assert brake.update(242, state, a, -.85, True) == -.85
  a.accel = -.15
  assert brake.update(244, state, a, -.20, True) == -.20
  assert brake.extra == 0.
  assert brake.update(246, state, a, -3.5, True) == -3.5 and brake.output is None


@pytest.mark.parametrize('demand,base,limit', [(-.5, -.54, .02), (-.2, -.52, .03), (-.5, -2.49, .01), (-1.5, -3.48, .02)])
def test_integral_and_request_budget(demand, base, limit):
  brake, state, cc = sample()
  state.aEgo = 0.
  cc.actuators.accel = demand
  for i in range(160):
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
  last_packed = math.floor(brake.output / .01 + .5) * .01
  assert last_packed == pytest.approx(-.99)  # after the integral trim at this speed
  cc.actuators.longControlState = 'stopping'
  if overtracking:
    state.aEgo = -.9
  for i in range(1, 80):
    base = -.85 - i * STOP_STEP
    result = brake.update(178+2*i, state, cc.actuators, base, True)
    assert result == pytest.approx(base if overtracking else min(base, last_packed))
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

  for _ in range(201):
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
  for frame in range(180, 500, 2):
    state.vEgo = state.vEgoRaw = MAX_SPEED + .5
    allowed = brake.eligible(state, a, cc.orientationNED, True, 3.6*state.vEgoRaw)
    assert not allowed
    assert brake.update(frame, state, a, -.85, allowed) == -.85
  state.vEgo = state.vEgoRaw = .45
  assert brake.update(500, state, a, -.85, True) == -.85
  assert brake.extra == 0. and len(brake.history) == 1


def test_rising_request_cannot_supply_its_own_history():
  brake, state, cc = sample()
  state.aEgo = -.25
  for i in range(40):
    cc.actuators.accel = -.25
    brake.update(2*i, state, cc.actuators, -.35, True)
  cc.actuators.accel = -1.
  for i in range(40, 53):
    brake.update(2*i, state, cc.actuators, -1.2, True)
    assert brake.extra == 0.
  brake.update(106, state, cc.actuators, -1.2, True)
  assert brake.extra == pytest.approx(.003)


@pytest.mark.parametrize('demand', [-2., -.05, 0., .2, math.nan, math.inf, -math.inf])
def test_pid_demand_outside_calibration(demand):
  brake, state, cc = sample()
  cc.actuators.accel = demand
  assert not brake.eligible(state, cc.actuators, cc.orientationNED, True, 1.62)


@pytest.mark.parametrize('off_ticks', [1, 5, 30, 50])
def test_brake_reapplication_discards_previous_deficit(off_ticks):
  brake, state, cc = settled()
  for j in range(off_ticks):
    assert brake.update(180+2*j, state, cc.actuators, -.45, False) == -.45
    assert not brake.history and brake.extra == 0.
  for j in range(SETTLE_PACKETS):
    # Speed initially rebounds. Substantial braking only arrives later.
    state.aEgo = .4 if j < 10 else -.7
    base = -.5 - j * .01
    assert brake.update(180+2*(off_ticks+j), state, cc.actuators, base, True) >= base
    assert brake.extra == 0.
  state.aEgo = 0.
  brake.update(180+2*(off_ticks+SETTLE_PACKETS), state, cc.actuators, -.85, True)
  assert brake.extra == 0.


def test_speed_taper_and_sensor_disagreement():
  def run(speed, mismatch=0.):
    brake, state, cc = sample()
    state.vEgo = speed
    state.vEgoRaw = speed - mismatch
    state.aEgo = -.42
    for j in range(90):
      brake.update(j*2, state, cc.actuators, -.8, True)
    return brake.extra

  assert 0. < run(1.65) < run(1.4) < run(.45)
  assert 0. < run(.21) < run(.45)
  assert run(.45, .005) == pytest.approx(run(.45))
  assert run(.45, .04) == 0.


def test_stopping_carry_fades_before_zero():
  brake, state, cc = settled()
  cc.actuators.longControlState = 'stopping'
  state.vEgoRaw = state.vEgo = .20
  brake.update(180, state, cc.actuators, -.852, True)
  assert 0. < brake.extra < MAX_CORRECTION
  state.vEgoRaw = state.vEgo = .15
  assert brake.update(182, state, cc.actuators, -.854, True) == -.854
  assert brake.extra == 0.


def test_demand_eases_and_integral_is_preserved():
  brake, state, cc = settled()
  cc.actuators.accel = -.2
  state.aEgo = -.1
  assert brake.update(180, state, cc.actuators, -.55, True) == pytest.approx(-.58)
  assert brake.extra == pytest.approx(.03)
  # Return to the nominal command immediately on loss of measured deficit.
  state.aEgo = -.22
  assert brake.update(182, state, cc.actuators, -.54, True) == -.54
  assert brake.extra == 0.


def test_stop_to_pid_requires_new_history():
  brake, state, cc = settled()
  cc.actuators.longControlState = 'stopping'
  brake.update(180, state, cc.actuators, -.802, True)
  assert brake.extra > 0. and not brake.history
  cc.actuators.longControlState = 'pid'
  assert brake.update(182, state, cc.actuators, -.6, True) == -.6
  assert brake.extra == 0.


def test_stock_acc_does_not_use_brake_controller(tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path))
  ci = CarInterface(*startup([eps()], alpha=False))
  ci.update([])
  assert not ci.CP.openpilotLongitudinalControl
  _, state, cc = sample()
  ci.CS.out = state
  ci.CS.lowspeed_source = 1.62
  for i in range(100):
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), i * 10_000_000)
    assert all(address != 0x1df for address, _, _ in frames)
  assert ci.CC.insight_brake.output is None and not ci.CC.insight_brake.history


@pytest.mark.parametrize('delay', [.1, .25, .8])
def test_fresh_history_covers_both_windows(delay):
  _, state, cc = sample()
  brake = InsightBrake(delay)
  count = max(SETTLE_PACKETS, math.ceil(delay / .02))
  for i in range(count):
    brake.update(2*i, state, cc.actuators, -.85, True)
    assert brake.extra == 0.
  brake.update(2*count, state, cc.actuators, -.85, True)
  assert brake.extra > 0.


def test_release_never_turns_into_added_braking():
  brake, state, cc = settled()
  cc.actuators.accel = 0.
  for demand in (0., .1, .5):
    cc.actuators.accel = demand
    flag = brake.eligible(state, cc.actuators, cc.orientationNED, True, 1.62)
    assert not flag and brake.update(180, state, cc.actuators, -.6, flag) == -.6
    assert brake.extra == 0. and not brake.history
