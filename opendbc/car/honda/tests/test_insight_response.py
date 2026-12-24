import pytest

from opendbc.car import structs
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.insight_response import Response
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup


def test_response_taper_and_return_to_native():
  r = Response()
  assert r.update(-.30, -.32, .33, 0.) == pytest.approx(-.92)
  assert r.update(-.15, -.16, .33, 0.) == pytest.approx(-.46)
  assert r.update(-.50, -.52, 2.65, 0.) == pytest.approx(-.52)
  assert r.update(.10, .10, .10, 0.) == pytest.approx(.06)
  assert r.update(.50, .50, .65, 0.) == pytest.approx(.50)
  assert r.update(.50, -.10, .10, 0.) == pytest.approx(-.10)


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
def test_response_clears_between_acc_sends(tmp_path, monkeypatch, event):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=event != "offset")
  ci = CarInterface(cp, sp)
  ctrl = ci.CC
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  cc.actuators.longControlState = "pid"
  cc.actuators.accel = -.5
  ci.update([(10_000_000, [])])
  state = ci.CS.out
  state.canValid, state.standstill = True, False
  state.vEgo = state.vEgoRaw = .60
  ci.CS.lowspeed_source = .60 * 3.6
  assert ctrl.insight_gas_offset == (event != "offset")
  for i in range(41):
    applied, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), (i + 1) * 10_000_000)
    if i == 0 and event != "offset":
      assert applied.accel == pytest.approx(-.92)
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
