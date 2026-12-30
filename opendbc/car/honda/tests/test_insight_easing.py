import pytest

from opendbc.car import structs
from opendbc.car.honda.insight_easing import ONE_MPH, BrakeEasing
from opendbc.car.honda.insight_response import Response
from opendbc.car.honda.insight_stop import classify_motion
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup

NOW = 1_000_000_000
SEND = 20_000_000


def slowing(request):
  return classify_motion(request, request, False, False, .2)


def approach(slope=1.1, ending=-.55, change=.012, command=-1.2, load=0., adaptive=0.):
  trim = BrakeEasing()
  outputs = []
  for k in range(26):
    speed = .68 + (25 - k) * slope * .02
    request = ending - (25 - k) * change
    trim.observe(NOW + k * SEND, True, slowing(request), request)
    outputs.append(trim.apply(speed, speed, command, load, adaptive))
  return trim, outputs


def test_excess_on_an_easing_approach():
  trim, outputs = approach()
  assert outputs[:15] == [-1.2] * 15
  assert .07 < trim.relief <= .20
  assert outputs[-1] == pytest.approx(-1.2 + trim.relief)
  assert all(-1.2 <= value < -.55 for value in outputs)
  assert max(b - a for a, b in zip(outputs, outputs[1:], strict=False)) <= .018001


@pytest.mark.parametrize('case', [
  {'slope': .5},  # falling short
  {'slope': .68},  # still responding to earlier, stronger requests
  {'change': 0.}, {'change': -.01}, {'ending': -.29}, {'ending': -1.55},
  {'adaptive': .08}, {'load': 1.1},  # no margin to the latch
])
def test_preserve_needed_braking(case):
  trim, outputs = approach(**case)
  assert not trim.relief and outputs[-1] == -1.2


def test_dont_dither_across_a_can_rounding_boundary():
  # Only .004 m/s² of compensation is available. Removing it would
  # switch the encoded request from -0.56 to -0.55.
  trim, commands = approach(ending=-.552, command=-.556)
  assert trim.trim > 0. and not trim.relief
  assert commands[-1] == -.556


def test_trim_cannot_cut_into_requested_effort_or_release_the_latch():
  assert approach(command=-.57)[1][-1] == pytest.approx(-.55)
  assert approach(load=1.05)[1][-1] == pytest.approx(-1.17)


@pytest.mark.parametrize('speed', [.05, ONE_MPH, 2 * ONE_MPH, 1.3])
def test_exact_boundaries(speed):
  trim, _ = approach()
  assert trim.relief
  trim.observe(NOW + 26 * SEND, True, slowing(-.54), -.54)
  assert trim.apply(speed, speed, -1.2, 0., 0.) == -1.2
  assert not trim.trim and not trim.relief


@pytest.mark.parametrize('fault', ['permission', 'stale', 'reverse', 'stronger', 'plan', 'clock', 'gap', 'raw', 'timing'])
def test_no_stale_relief(fault):
  trim, _ = approach()
  assert trim.relief
  now = NOW + 25 * SEND
  if fault not in ('raw', 'timing'):
    target = -.7 if fault == 'stronger' else -.55
    vote = {'stale': None, 'reverse': slowing(.05), 'plan': slowing(-.8)}.get(fault, slowing(target))
    trim.observe(now + {'gap': 55_000_000, 'clock': 0}.get(fault, SEND // 2), fault != 'permission', vote, target)
  trim.observe(now + (60_000_000 if fault == 'timing' else SEND), True, slowing(-.54), -.54)
  assert trim.apply(.66, .86 if fault == 'raw' else .66, -1.2, 0., 0.) == -1.2
  assert not trim.relief and not trim.trim


@pytest.mark.parametrize("withdrawal", ["none", "pedal", "panda", "missing", "stop", "gas", "fault", "renew"])
def test_easing_on_wire_and_withdrawal_between_sends(tmp_path, monkeypatch, withdrawal):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  ctrl = ci.CC
  ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
  ctrl.gasalpha = .4
  baseline = Response()
  ci.update([(NOW, [])])
  state = ci.CS.out
  cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  try:
    for i in range(53):
      k = i // 2
      speed = .68 + (25 - k) * .022
      now = NOW + i * (SEND // 2)
      case = withdrawal if i == 51 else "none"
      request = -.90 if case == "renew" else -.55 - (25 - k) * .012
      cc.actuators.longControlState = "stopping" if case == "stop" else "pid"
      cc.actuators.accel = request
      state.vEgo = state.vEgoRaw = speed
      ci.CS.lowspeed_source = speed * 3.6
      state.aEgo = -1.1
      state.canValid, state.standstill, state.canTimeout = True, False, case == "fault"
      state.brakePressed, state.gasPressed = case == "pedal", case == "gas"
      ctrl.insight_gas_offset_panda_authority = case != "panda"
      ctrl.insight_stop_intent = None if case == "missing" else slowing(request)
      out, sends = ci.apply(cc.as_reader(), structs.CarControlSP(), now)
      if i % 2 == 0 and (i <= 50 or withdrawal == "none"):
        # Response fully replaces native feedback at this speed. Recompute
        # the original map independently, then verify the applied delta.
        mapped = baseline.update(cc.actuators.accel, 0., state.vEgo, state.aEgo)
        expected = mapped + ctrl.insight_easing.relief - ctrl.insight_adaptive.trim
        assert out.accel == pytest.approx(expected, abs=1.e-6)
      if i == 50 or (i == 52 and withdrawal == "none"):
        assert ctrl.insight_easing.relief > .05
        assert ctrl.insight_braking and out.accel < request
        data, = [d for addr, d, bus in sends if addr == 0x1df and bus == 1]
        assert int.from_bytes(data[:2], "big", signed=True) == -30000
        encoded = (int.from_bytes(data[3:5], "big", signed=True) >> 5) * .01
        assert encoded == pytest.approx(out.accel, abs=.00501)
      elif i >= 51 and withdrawal != "none":
        assert not ctrl.insight_easing.relief and not ctrl.insight_easing.trim
  finally:
    ctrl.finish_gas_learning()
