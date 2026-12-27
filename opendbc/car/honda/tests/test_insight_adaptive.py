import math

import pytest

from opendbc.car import structs
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.carstate import CarState
from opendbc.car.honda.insight_adaptive import AdaptiveBrake
from opendbc.car.honda.insight_stop import classify
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup

NOW = 10**9
TICK = 10**7


def send(a, i, *, v=1., raw=None, target=-.4, model=-.4, accel=-.4, pitch=0., command=-.9, creep=0., braking=True, confirmed=False):
  vote = classify(target, model, confirmed, confirmed, .1)
  a.observe(NOW + 2 * i * TICK, vote, True, accel)
  return a.update(v, v if raw is None else raw, pitch, command, creep, braking)


def test_feedback_uses_delayed_velocity_and_unwinds():
  a = AdaptiveBrake()
  assert all(send(a, i, v=1.5) == 0 for i in range(23))
  for i in range(23, 80):
    old = a.trim
    assert 0 <= send(a, i, v=1.5) - old <= .010001
  assert a.trim == pytest.approx(.50)
  # Measured deceleration exceeds the demand. Remove extra effort, never reduce native braking.
  for i in range(80, 125):
    old = a.trim
    assert 0 <= send(a, i, v=1.5 - (i - 79) * .02) and old - a.trim <= .018001
  assert a.trim == 0.


def test_matched_motion_and_inconsistent_signals():
  a = AdaptiveBrake()
  for i in range(80):
    assert send(a, i, v=1.9 - i * .008) == 0.
  a.reset()
  for i in range(23):
    send(a, i)
  assert send(a, 23, raw=.89) == 0.
  # Irregular cadence cannot create a new correction.
  assert send(a, 27) == 0. and len(a.history) == 1


@pytest.mark.parametrize("change", [{"model": .001}, {"target": 0.}, {"accel": 0.}, {"command": -.0}, {"model": math.nan}])
def test_immediate_withdrawal(change):
  a = AdaptiveBrake()
  a.prior = lambda speed, cmd: .12
  for i in range(30):
    send(a, i)
  assert a.feed > 0 and a.trim > 0
  assert not send(a, 30, **change)
  assert not a.history and a.feed == a.integral == 0.
  assert not a.shortfall and not send(a, 31)


@pytest.mark.parametrize("change", [{"braking": False}, {"v": .44}, {"raw": .42}, {"pitch": .026}, {"command": -2.1},
                                    {"command": -.19}, {"confirmed": True}])
def test_prior_requires_supporting_conditions(change):
  a = AdaptiveBrake()
  a.prior = lambda speed, cmd: pytest.fail("prior accessed outside its operating region")
  for i in range(32):
    send(a, i, **change)
  assert a.shortfall > 0. and a.feed == 0.


def test_prior_needs_an_actual_shortfall_and_cannot_create_one():
  a, live = AdaptiveBrake(), AdaptiveBrake()
  a.prior = lambda speed, cmd: .16
  for i in range(50):
    v = 1.9 - .008 * i
    assert send(a, i, v=v) == send(live, i, v=v) == 0.
  # Measured response weakens by 0.18 m/s². A supported prior changes
  # commands sooner than live feedback alone, with the same total cap.
  for i in range(50, 72):
    v -= .0044
    send(a, i, v=v)
    send(live, i, v=v)
    assert a.feed <= .18 - .055 + 1e-6
  assert a.trim > live.trim > 0.
  for i in range(72, 105):
    v -= .014
    send(a, i, v=v)
  assert a.feed == 0. and a.trim == 0.


def test_shared_budget_taper_and_floor():
  a = AdaptiveBrake()
  a.prior = lambda speed, cmd: .16
  for i in range(80):
    send(a, i)
  assert a.trim == pytest.approx(.50)
  assert send(a, 80, v=2.55) == pytest.approx(.50 / 6)
  assert send(a, 81, v=.06) == pytest.approx(.025)
  for i in range(82, 162):
    assert 0. <= send(a, i, v=.35, creep=.30) <= .20
  assert a.trim == pytest.approx(.20)
  for i in range(162, 200):
    assert 0. <= send(a, i, command=-3.46) <= .040001
  assert send(a, 200, command=-3.5) == 0.


@pytest.mark.parametrize("withdraw", ["stale", "go", "stopping", "gasPressed", "brakePressed", "stockAeb", "regenBraking",
                                      "canTimeout", "espActive", "brakeHoldActive", "standstill", "authority", "speed", "active"])
def test_live_controller_withdrawal_between_packets(tmp_path, monkeypatch, withdraw):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  c = ci.CC
  assert isinstance(c, CarController)
  assert isinstance(ci.CS, CarState)
  a = c.insight_adaptive
  c.insight_gas_offset_panda_ready = c.insight_gas_offset_panda_authority = True
  ci.update([(TICK, [])])
  state = ci.CS.out
  state.canValid = True
  state.standstill = False
  state.vEgo = state.vEgoRaw = 1.
  ci.CS.lowspeed_source = 3.6
  state.aEgo = 0.
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = 'pid'
  cc.actuators.accel = -.8
  a.prior = lambda speed, cmd: .08

  def tick(i, request=-.8, missing=False):
    if not missing:
      c.insight_stop_intent = classify(request, request, False, False, .2)
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), NOW + i * TICK)
    return [p for addr, p, bus in frames if addr == 0x1df and bus == 1]

  try:
    for i in range(61):
      packet = tick(i)
    assert a.trim > a.feed > 0.
    assert len(packet) == 1 and packet[0][4] & 4
    command = (int.from_bytes(packet[0][3:5], 'big', signed=True) >> 5) * .01
    assert command == pytest.approx(c.last_applied_brake - a.trim, abs=.0051)
    if withdraw == "authority":
      c.insight_gas_offset_panda_authority = False
    elif withdraw == "speed":
      state.vEgo = state.vEgoRaw = 2.66
    elif withdraw == "stopping":
      cc.actuators.longControlState = 'stopping'
    elif withdraw == "active":
      cc.longActive = False
    elif withdraw not in ("stale", "go"):
      setattr(state, withdraw, True)
    assert not tick(61, .2 if withdraw == "go" else -.8, withdraw == "stale")
    assert not a.history and a.trim == a.feed == a.integral == 0.
    assert a.prior is not None
  finally:
    c.finish_gas_learning()


@pytest.mark.parametrize("interrupt", ["none", "stale", "go", "clock", "vote", "brake", "rest", "cancel"])
def test_confirmed_stop_transfers_only_live_feedback(interrupt):
  a = AdaptiveBrake()
  a.prior = lambda speed, cmd: .10
  for i in range(52):
    send(a, i)
  live = a.trim - a.feed
  assert live > a.feed > 0.
  now = NOW + 103 * TICK
  stop = classify(-.2, -.2, True, True, 0.)
  a.observe(now, stop, False, -.5, stopping=True)
  assert a.carry == pytest.approx(live)
  assert not a.history and a.trim == a.feed == a.integral == a.shortfall == 0.

  # A withdrawal on either tick cannot leave a correction for a future stop.
  if interrupt == "clock":
    now += 60_000_000
  vote = {"stale": None, "vote": classify(-.2, -.2, True, False, 0.), "go": classify(-.2, .01, True, True, 0.)}.get(interrupt, stop)
  a.observe(now + TICK, vote, False, -.5, stopping=interrupt != "cancel")
  used = a.update(.25, 0. if interrupt == "rest" else .25, 0., -.8, .05, interrupt != "brake", previous=-1.)
  if interrupt != "none":
    assert used == a.carry == 0.
  else:
    assert used == pytest.approx(live)
    assert a.carry == pytest.approx(live - .018)

  for i in range(2, 36):
    a.observe(now + i * TICK, stop, False, -.5, stopping=True)
    if i % 2:
      old = used
      used = a.update(.25, .25, 0., -.8, .05, True, previous=-.8 - old)
      assert used == pytest.approx(max(0., old - .018))
  assert used == a.carry == 0.


@pytest.mark.parametrize(("previous", "creep", "recovery", "expected"), [
  (-1.2, 0., 0., .30), (-.9, 0., 0., .10), (-.7, 0., 0., 0.), (-1.2, .25, 0., .05), (-1.2, 0., .18, .12), (-1.2, 0., .33, 0.),
])
def test_carry_cannot_deepen_braking_or_stack(previous, creep, recovery, expected):
  a = AdaptiveBrake()
  for i in range(80):
    send(a, i, v=.32)
  assert a.trim == pytest.approx(.50)
  a.observe(NOW + 160 * TICK, classify(-.2, -.2, True, True, .1), False, -.5, stopping=True)
  assert a.carry == pytest.approx(.30)
  assert a.update(.30, .30, 0., -.8, creep, True, previous, recovery) == pytest.approx(expected)


@pytest.mark.parametrize("withdraw", ["none", "stale", "gasPressed", "brakePressed", "standstill", "authority", "go"])
def test_stop_handoff_between_acc_sends(monkeypatch, tmp_path, withdraw):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  c = ci.CC
  assert isinstance(c, CarController)
  assert isinstance(ci.CS, CarState)
  c.insight_gas_offset_panda_ready = c.insight_gas_offset_panda_authority = True
  ci.update([(TICK, [])])
  state = ci.CS.out
  state.canValid = True
  state.standstill = False
  state.vEgo = state.vEgoRaw = .32
  ci.CS.lowspeed_source = .32 * 3.6
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.accel = -.5

  def tick(i, stop=False):
    cc.actuators.longControlState = 'stopping' if stop else 'pid'
    if i != 103 or withdraw != "stale":
      c.insight_stop_intent = classify(-.5, .02 if i == 103 and withdraw == "go" else -.5, stop, stop, 0.)
    ci.apply(cc.as_reader(), structs.CarControlSP(), NOW + i * TICK)

  try:
    for i in range(101):
      tick(i)
    before = c.accel
    assert c.insight_braking and c.insight_adaptive.trim > .15
    tick(101, True)
    tick(102, True)
    assert c.accel == pytest.approx(before)
    assert c.insight_adaptive.carry > .1
    if withdraw == "authority":
      c.insight_gas_offset_panda_authority = False
    elif withdraw in ("gasPressed", "brakePressed", "standstill"):
      setattr(state, withdraw, True)
    tick(103, True)
    assert (c.insight_adaptive.carry > 0.) == (withdraw == "none")
    c.insight_gas_offset_panda_authority = True
    state.gasPressed = state.brakePressed = state.standstill = False
    tick(104, True)
    if withdraw != "none":
      assert c.insight_adaptive.carry == 0.
      assert c.accel == pytest.approx(c.stop_response.previous)
  finally:
    c.finish_gas_learning()
