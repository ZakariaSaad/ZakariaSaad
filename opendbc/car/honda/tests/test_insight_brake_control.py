import pytest

from opendbc.car import structs
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.carstate import CarState
from opendbc.car.honda.insight_handoff import BrakeHandoff
from opendbc.car.honda.insight_stop import StopResponse, classify_motion
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup

NOW = 1_000_000_000
TICK = 10_000_000
GO = classify_motion(.5, .2, False, False, 1.)
STOP = classify_motion(-.1, -.05, True, True, 0.)


def test_distinct_stop_and_launch_evidence():
  assert GO.departing and not STOP.departing
  for p, m, ps, ms in [(.2, .2, True, False), (.2, .2, False, True), (.5, 0., False, False), (-.1, .3, False, False)]:
    assert not classify_motion(p, m, ps, ms, 0.).departing
  assert classify_motion(float('inf'), .2, False, False, .1) is None
  response = StopResponse()
  response.observe(NOW, GO, True, 0., 0., .2, False, True)
  assert not response.last_ns and not response.retain


@pytest.mark.parametrize("rate,confirmed_at", [(.5, 5), (.2, 12)])
def test_project_output_before_committing_integral(rate, confirmed_at):
  h = BrakeHandoff()
  integral, previous = -1.6, -.65
  for i in range(confirmed_at):
    assert not h.observe(2 * i, NOW + 2 * i * TICK, True, GO, 0., 0., rate, True, i == 0)
    applied, stored = h.release(2 * i, integral, rate, previous, True, i == 0, False, 0., 0., 0.)
    if i + 1 < confirmed_at:
      assert stored == pytest.approx(integral + .02)
      assert rate + applied == pytest.approx(previous)
    else:
      assert stored == applied
      assert rate + applied == pytest.approx(previous + .08)
    integral, previous = stored, rate + applied


@pytest.mark.parametrize("issue", ["invalid", "clock", "missing", "speed", "mismatch", "timeout"])
def test_cancel_requires_continuous_permission_and_recent_hold(issue):
  h = BrakeHandoff()
  h.observe(0, NOW, True, GO, 0., 0., .5, True, True)
  h.release(0, -1., .5, -.6, True, True, False, 0., 0., 0.)
  if issue == "timeout":
    for frame in range(1, 131):
      h.observe(frame, NOW + frame * TICK, True, GO, 0., 0., .5, True, False)
    assert not h.observe(131, NOW + 131 * TICK, True, STOP, 0., 0., .5, True, False)
  else:
    h.observe(1, NOW if issue == "clock" else NOW + TICK, issue != "invalid", None if issue == "missing" else GO,
              .3 if issue == "mismatch" else 0., .45 if issue == "speed" else 0., .5, True, False)
    assert not h.observe(2, NOW + 2 * TICK, True, STOP, 0., 0., .5, True, False)
  assert not h.returning and not h.rate


def test_weak_launch_can_cancel_without_accelerated_unwind():
  h = BrakeHandoff()
  weak = classify_motion(.014, .014, False, False, .2)
  h.observe(0, NOW, True, weak, 0., 0., .014, True, True)
  assert h.release(0, -1., .014, -.6, True, True, False, 0., 0., 0.) == pytest.approx((-.98, -.98))
  assert h.observe(1, NOW + TICK, True, STOP, 0., 0., .014, True, False)
  assert h.returning
  assert not h.observe(2, NOW + 2 * TICK, True, STOP, 0., 0., -.04, False, False)
  assert h.returning


@pytest.fixture
def insight(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  ctrl = ci.CC
  assert isinstance(ctrl, CarController) and isinstance(ci.CS, CarState)
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  ci.update([(TICK, [])])
  state = ci.CS.out
  state.canValid = True
  state.standstill = False
  state.vEgo = state.vEgoRaw = 1.5
  ci.CS.lowspeed_source = 1.5 * 3.6
  ctrl.gasalpha, ctrl.gasfactor, ctrl.windfactor = .4, 1., 1.
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = 'pid'

  def send(intent, target):
    ctrl.insight_stop_intent = intent
    cc.actuators.accel = target
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), NOW + ctrl.frame * TICK)
    assert cc.actuators.longControlState == 'pid' and cc.actuators.accel == pytest.approx(target)
    return next(data for addr, data, bus in frames if addr == 0x1df and bus == 1)

  try:
    yield ci, ctrl, state, send
  finally:
    ctrl.finish_gas_learning()


@pytest.mark.parametrize("prior,measured,expected", [(False, 0., True), (False, -.12, False), (True, -.12, True)])
def test_max_alpha_brake_selection_and_signed_coast(insight, prior, measured, expected):
  _, ctrl, state, send = insight
  state.aEgo = measured
  ctrl.insight_braking = prior
  data = send(classify_motion(-.1, -.1, False, False, .5), -.1)
  assert ctrl.insight_braking == expected
  gas = int.from_bytes(data[:2], 'big', signed=True)
  assert gas == -30000 if expected else -128 <= gas < 0


@pytest.mark.parametrize("stop,limited", [(True, False), (True, True), (False, False)])
def test_stop_vote_suppresses_only_positive_signed_gas(insight, stop, limited):
  _, ctrl, state, send = insight
  state.aEgo = -.12
  ctrl.bosch_last_gas = 0. if limited else 200.
  data = send(classify_motion(-.1, -.1, stop, stop, .5), -.1)
  gas = int.from_bytes(data[:2], 'big', signed=True)
  assert not ctrl.insight_braking
  if limited:
    assert -128 <= gas < 0
  elif stop:
    assert gas == -30000
  else:
    assert gas > 0


@pytest.mark.parametrize("gas,expected", [(127.49, -1), (128.49, 0), (128.50, -30000)])
def test_stop_vote_uses_rounded_signed_word(insight, gas, expected):
  _, ctrl, state, send = insight
  state.aEgo = -.12
  ctrl.bosch_last_gas = gas - 60.  # Place the ramp limit at the packing boundary.
  data = send(classify_motion(-.1, -.1, True, True, .5), -.1)
  assert not ctrl.insight_braking
  assert int.from_bytes(data[:2], 'big', signed=True) == expected
  assert ctrl.bosch_last_gas == (0. if expected == -30000 else gas)


def test_canceled_launch_with_older_positive_control_packet(insight):
  ci, ctrl, state, send = insight
  state.standstill = True
  state.vEgo = state.vEgoRaw = state.aEgo = ci.CS.lowspeed_source = 0.
  ctrl.stopping_counter, ctrl.insight_braking, ctrl.accel = 5, True, -.8
  ctrl.brake_handoff.observe(0, NOW - TICK, True, GO, 0., 0., .2, True, True)
  data = send(STOP, .2)
  assert ctrl.brake_handoff.returning and ctrl.stop_response.acquire
  assert ctrl.accel <= -.72 and ctrl.insight_braking
  assert data[4] & 0x1c == 0x0c and data[7] & 0x40
  assert int.from_bytes(data[:2], 'big', signed=True) == -30000
