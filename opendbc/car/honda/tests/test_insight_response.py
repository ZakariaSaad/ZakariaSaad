import pytest

from opendbc.car import structs
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.insight_response import Response
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup


def test_response_taper_and_return_to_native():
  r = Response()
  assert r.update(-.30, -.32, .33, 0.) == pytest.approx(-.92)
  assert r.update(-.15, -.16, .33, 0.) == pytest.approx(-.57625)
  assert r.update(-.50, -.52, 2.65, 0.) == pytest.approx(-.52)
  assert r.update(.10, .10, .10, 0.) == pytest.approx(.06)
  assert r.update(.50, .50, .65, 0.) == pytest.approx(.50)
  assert r.update(.50, -.10, .10, 0.) == pytest.approx(-.10)


@pytest.mark.parametrize("speed,scale", [(.33, .95), (.45, .95), (.64, .875), (.83, .80), (1., .80)])
def test_gentle_braking_speed_fade(speed, scale):
  r = Response()
  # Compare the compensation with the full correction at the same speed.
  loss = -.30 - r.update(-.30, -.30, speed, 0.)
  assert r.update(-.24, -.24, speed, 0.) == pytest.approx(-.24 - scale * loss)


@pytest.mark.parametrize("demand", [-.01, -.06, -.30, -.50])
def test_near_coast_and_stronger_demand_unchanged(demand):
  r = Response()
  assert r.update(demand, demand, .33, 0.) == pytest.approx(demand - min(1., -demand / .30) * .62)


@pytest.mark.parametrize("bias", [-.25, 0., .30])
def test_gentle_braking_is_bounded_and_monotone(bias):
  for speed in (.1, .33, .45, .64, .83):
    r = Response()
    r.bias = bias
    full = -.30 - r.update(-.30, -.30, speed, 0.)
    last = 0.
    for i in range(1, 301):
      request = -i / 1000
      r = Response()
      r.bias = bias
      correction = request - r.update(request, request, speed, 0.)
      assert last - 1e-9 <= correction <= full + 1e-9
      assert correction - last < .01
      last = correction


@pytest.mark.parametrize("observed,limit", [(0., .30), (-1.5, -.25)])
def test_delayed_feedback_and_reset(observed, limit):
  r = Response()
  for _ in range(19):
    assert r.update(-.5, -.5, .60, observed) == pytest.approx(-.92)
  r.update(-.2, -.2, .60, observed)
  assert r.bias == pytest.approx(.02 * .7 * (observed + .5))
  for _ in range(200):
    r.update(-.5, -.5, .60, observed)
  assert r.bias == limit
  r.update(0., 0., .60, 0.)
  assert not r.history and r.bias == 0.


@pytest.mark.parametrize("event", ["brakePressed", "gasPressed", "standstill", "offset", "authority", "speed", "source", "canValid"])
@pytest.mark.parametrize("demand,expected", [(-.5, -.92), (-.24, -.24 - .42 * (.8 + .15 * .23 / .38))])
def test_response_clears_between_acc_sends(tmp_path, monkeypatch, event, demand, expected):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=event != "offset")
  ci = CarInterface(cp, sp)
  ctrl = ci.CC
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = "pid"
  cc.actuators.accel = demand
  ci.update([(10_000_000, [])])
  state = ci.CS.out
  state.canValid, state.standstill = True, False
  state.vEgo = state.vEgoRaw = .60
  ci.CS.lowspeed_source = .60 * 3.6
  assert ctrl.insight_gas_offset == (event != "offset")
  for i in range(41):
    applied, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), (i + 1) * 10_000_000)
    if i == 0 and event != "offset":
      assert applied.accel == pytest.approx(expected)
      packet, = [buf for addr, buf, bus in frames if addr == 0x1df and bus == CanBus(cp).pt]
      assert int.from_bytes(packet[:2], "big", signed=True) == -30000
  if event == "offset":
    assert not ctrl.response_active and not ctrl.response.history
    return
  assert ctrl.response_active and ctrl.response.bias > 0.
  if event == "authority":
    ctrl.insight_gas_offset_panda_authority = False
  elif event == "speed":
    state.vEgo = state.vEgoRaw = 2.7
    ci.CS.lowspeed_source = 2.7 * 3.6
  elif event == "source":
    ci.CS.lowspeed_source = 0.
  else:
    setattr(state, event, event != "canValid")
  ci.apply(cc.as_reader(), structs.CarControlSP(), 420_000_000)
  assert not ctrl.response_active and not ctrl.response.history and ctrl.response.bias == 0.


def test_stopping_still_uses_native_ramp(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  ci.CC.insight_gas_offset_panda_ready = ci.CC.insight_gas_offset_panda_authority = True
  ci.update([(10_000_000, [])])
  state = ci.CS.out
  state.canValid, state.standstill = True, False
  state.vEgo = state.vEgoRaw = .30
  ci.CS.lowspeed_source = .30 * 3.6
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = "stopping"
  cc.actuators.accel = -.6
  ci.CC.last_applied_brake = -.5
  applied, _ = ci.apply(cc.as_reader(), structs.CarControlSP(), 10_000_000)
  assert ci.CC.response_active
  assert applied.accel == pytest.approx(-.502)


@pytest.mark.parametrize("event", ["intent", "speed", "request", "brakePressed", "gasPressed", "authority", "standstill", "canTimeout"])
def test_creep_on_wire_and_reset_between_acc_sends(tmp_path, monkeypatch, event):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  ctrl = ci.CC
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  ci.update([(10_000_000, [])])
  state = ci.CS.out
  state.canValid, state.standstill = True, False
  state.vEgo = state.vEgoRaw = .40
  ci.CS.lowspeed_source = .40 * 3.6
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = "pid"
  cc.actuators.accel = -.20
  ctrl.insight_creep_target = -.20

  def tick(i):
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), (i + 1) * 10_000_000)
    return [int.from_bytes(data[3:5], "big", signed=True) >> 5 for addr, data, bus in frames if addr == 0x1DF and bus == 1]

  initial, = tick(0)
  for i in range(1, 20):
    assert tick(i) == ([] if i % 2 else [initial])
  stepped, = tick(20)
  assert stepped < initial
  assert stepped == round(100 * Response().update(-.25, -.20, .40, 0.))
  assert ctrl.response.creep_extra == .05

  obj, field, value = {
    "intent": (ctrl, "insight_creep_target", 0.),
    "speed": (state, "vEgo", .448),
    "request": (cc.actuators, "accel", 0.),
    "authority": (ctrl, "insight_gas_offset_panda_authority", False),
  }.get(event, (state, event, True))
  previous = getattr(obj, field)
  setattr(obj, field, value)
  assert not tick(21)
  assert ctrl.response.creep_extra == 0.
  setattr(obj, field, previous)
  tick(22)
  assert ctrl.response.creep_extra == 0.
