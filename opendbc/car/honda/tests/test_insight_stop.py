from types import SimpleNamespace as NS

import pytest

from opendbc.car import structs
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.carstate import CarState
from opendbc.car.honda.insight_stop import StopResponse, classify, stop_intent
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup

NOW = 1_000_000_000
TICK = 10_000_000


class Messages(dict):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.logMonoTime = dict.fromkeys(self, NOW)
    self.alive = dict.fromkeys(self, True)
    self.valid = dict.fromkeys(self, True)


@pytest.mark.parametrize("departure", [False, True])
def test_intent_freshness_and_horizon(departure):
  velocity = NS(x=[.002] * 33, t=[1.9140625] * 33)
  model = NS(action=NS(desiredAcceleration=.014, shouldStop=False), velocity=velocity)
  plan = NS(aTarget=-.002, shouldStop=False, modelMonoTime=NOW)
  sm, controls = Messages(modelV2=model, longitudinalPlan=plan), Messages(carControl=None)
  assert stop_intent(sm, controls, NOW).quiet
  if departure:
    plan.aTarget, model.action.desiredAcceleration = .3, .2
    assert stop_intent(sm, controls, NOW).departing
    plan.shouldStop = True
    assert not stop_intent(sm, controls, NOW).departing
    plan.shouldStop = False
  # Freshness applies to departure samples just as it does to a quiet hold.
  for stream in (sm, controls):
    for topic in stream:
      for flags in (stream.valid, stream.alive):
        flags[topic] = False
        assert stop_intent(sm, controls, NOW) is None
        flags[topic] = True
      for stamp in (0, NOW + 1, NOW - 150_000_001):
        stream.logMonoTime[topic] = stamp
        assert stop_intent(sm, controls, NOW) is None
        stream.logMonoTime[topic] = NOW
  plan.modelMonoTime = NOW - 150_000_001
  assert stop_intent(sm, controls, NOW) is None
  plan.modelMonoTime = NOW
  plan.aTarget, model.action.desiredAcceleration = -.002, .014
  for field, bad in (("x", []), ("t", []), ("t", [.3] * 33), ("x", [float("nan")] * 33)):
    old = getattr(velocity, field)
    setattr(velocity, field, bad)
    assert not stop_intent(sm, controls, NOW).quiet
    setattr(velocity, field, old)
  for bad in (float('nan'), float('inf'), .10):
    assert classify(bad, 0., True, True, .02) is None
    assert classify(0., bad, True, True, .02) is None


def observe(response, tick, vote=False, plan=-.04, model=-.04, cc=-.04, forecast=.3, speed=0., raw=0., valid=True, braking=True):
  intent = classify(plan, model, vote, vote, forecast)
  response.observe(NOW + tick * TICK, intent, valid, speed, raw, cc, vote, braking)


def armed():
  response = StopResponse()
  for i in range(-14, 0):
    observe(response, i, vote=True)
    if i % 2 == 0:
      response.apply(-.75, .5)
  return response


@pytest.mark.parametrize("offset,requested,expected", [(.20, -.3, -.60), (.59, -.8, -.73), (.89, -.8, -1.), (.89, -1.2, -1.03), (1.1, -2., -1.10)])
def test_recovery_and_bounds(offset, requested, expected):
  response = StopResponse()
  previous = 0.
  for i in range(20):
    observe(response, i * 2, vote=True, braking=False)
    command = response.apply(-.03, offset, requested)
    assert previous - .080001 <= command <= previous
    previous = command
  assert command == pytest.approx(expected)
  assert response.apply(-1.7, offset, requested) == -1.7


@pytest.mark.parametrize("changes", [
  {"valid": False}, {"braking": False}, {"forecast": .60}, {"forecast": None}, {"forecast": float('nan')},
  {"raw": .05}, {"speed": -.05}, {"plan": .01}, {"model": .01}, {"cc": .01}, {"raw": .44704}, {"speed": .45},
])
def test_negative_gap_requires_initial_permission(changes):
  r = armed()
  observe(r, 0, **changes)
  assert not r.retain
  observe(r, 1)
  assert not r.retain


@pytest.mark.parametrize("plan,forecast,ticks", [(.014, -.008, 16), (-.04, .3, 180)])
def test_hold_limit(plan, forecast, ticks):
  r = armed()
  for i in range(ticks + 1):
    observe(r, i, plan=plan, model=plan, cc=plan, forecast=forecast)
    assert r.retain == (i < ticks)
    if i % 2 == 0:
      assert r.apply(plan, .4) == (-.75 if i < ticks else plan)


def test_no_rearming_on_a_flicker_or_stale_clock():
  r = armed()
  observe(r, 0)
  assert r.retain
  observe(r, 1, vote=True)
  observe(r, 2)
  assert not r.retain
  for i in (0, -1, 6):
    r = armed()
    observe(r, 0)
    observe(r, i)
    assert not r.retain
  r = armed()
  observe(r, 0, plan=.014, model=.014, cc=.014, forecast=.002)
  assert r.retain
  for i in range(1, 17):
    observe(r, i, forecast=.002)
  assert not r.retain  # A quiet gap cannot become an extended hold.


def test_return_while_pid_is_still_active():
  r = armed()
  observe(r, 0, plan=0., model=0., cc=0., forecast=.002)
  assert r.apply(0., .4) == -.75
  intent = classify(-.2, -.2, True, True, .002)
  for i in range(1, 17):
    r.observe(NOW + i * TICK, intent, True, 0., 0., -.05, False, True)
    assert r.retain == (i < 16)
    assert not r.acquire
    if i % 2 == 0:
      assert r.apply(-.05, .4) == (-.75 if i < 16 else -.05)
  r = armed()
  observe(r, 0)
  r.observe(NOW + TICK, intent, True, 0., 0., -.05, False, True)
  assert r.retain and not r.acquire
  observe(r, 2, vote=True)
  assert r.acquire and not r.retain
  assert r.apply(-.05, .4) == -.60
  observe(r, 3)
  assert not r.retain


def test_release_on_changed_forecast_or_go():
  for changes in ({"forecast": 1.20}, {"forecast": None}, {"cc": .5}, {"model": .1}, {"plan": .1}):
    r = armed()
    observe(r, 0)
    observe(r, 1, forecast=.8)
    assert r.retain
    observe(r, 2, **changes)
    assert not r.retain
    assert r.apply(.4, .4) == .4
  r = armed()
  observe(r, 0)
  assert r.apply(-.04, .8) == -.04
  assert not r.retain


@pytest.mark.parametrize("withdraw", [None, "authority", "gasPressed", "brakePressed", "canTimeout", "missing", "espActive", "regenBraking"])
def test_brake_and_standstill_on_wire(tmp_path, monkeypatch, withdraw):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  ctrl = ci.CC
  assert isinstance(ctrl, CarController)
  assert isinstance(ci.CS, CarState)
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  ci.update([(TICK, [])])
  state = ci.CS.out
  state.canValid = state.standstill = True
  state.vEgo = state.vEgoRaw = state.aEgo = ci.CS.lowspeed_source = 0.
  ctrl.gasalpha = .4
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .02, 0.])

  def tick(i, vote, target, missing=False):
    cc.actuators.longControlState = 'stopping' if vote else 'pid'
    cc.actuators.accel = target
    if not missing:
      ctrl.insight_stop_intent = classify(target, target, vote, vote, .002)
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), NOW + i * TICK)
    packets = [data for addr, data, bus in frames if addr == 0x1df and bus == 1]
    assert len(packets) == 1 - i % 2
    assert ctrl.insight_stop_intent is None
    return packets[0] if packets else None

  try:
    for i in range(36):
      tick(i, True, -.45)
    assert ctrl.insight_braking and ctrl.last_applied_brake == pytest.approx(-.036)
    held = tick(36, False, .014)
    assert ctrl.stop_response.retain
    assert held[4] & 0x1c == 0x0c and held[7] & 0x40
    assert int.from_bytes(held[:2], 'big', signed=True) == -30000
    if withdraw == 'authority':
      ctrl.insight_gas_offset_panda_authority = False
    elif withdraw and withdraw != 'missing':
      setattr(state, withdraw, True)
    tick(37, False, .014, withdraw == 'missing')
    ctrl.insight_gas_offset_panda_authority = True
    if withdraw and withdraw not in ('authority', 'missing'):
      setattr(state, withdraw, False)
    tick(38, False, .014)
    assert ctrl.stop_response.retain == (withdraw is None)
    tick(39, False, .45)
    go = tick(40, False, .45)
    assert not ctrl.stop_response.retain
    assert go[4] & 0x1c == 0x10
  finally:
    ctrl.finish_gas_learning()
