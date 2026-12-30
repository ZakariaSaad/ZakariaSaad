import pytest

from opendbc.car import structs
from opendbc.car.honda.insight_hold import HoldTransition
from opendbc.car.honda.insight_stop import StopResponse, classify_motion
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import eps, startup


NOW = 1_000_000_000
TICK = 10_000_000
STOP = classify_motion(-.1, -.1, True, True, 0.)
GO = classify_motion(.55, .25, False, False, 1.)
GAP = classify_motion(-.1, -.1, False, False, 0.)


def tick(h, stop, i, intent=STOP, speed=0., raw=0., valid=True, braking=True, accel=-.2, now=None):
  stamp = NOW + i * TICK if now is None else now
  stop.observe(stamp, intent, valid, speed, raw, accel, intent == STOP, braking)
  h.observe(stamp, stop, intent, speed, raw, accel, braking)


@pytest.mark.parametrize("change", [
  {"intent": None}, {"intent": GO}, {"intent": GAP}, {"valid": False}, {"braking": False},
  {"accel": 0.}, {"speed": .10}, {"raw": .10}, {"raw": float("nan")}, {"now": NOW}, {"now": NOW + 60_000_000},
])
def test_one_tick_withdrawal_clears_anchor(change):
  h, stop = HoldTransition(), StopResponse()
  tick(h, stop, 0)
  assert h.apply(0, -1., True) == -1.
  tick(h, stop, 1, **change)
  tick(h, stop, 2)
  assert h.apply(2, -.60, True) == -.60


@pytest.mark.parametrize("target,expected", [(-1.6, -1.6), (-1.1, -1.1), (-1., -1.06), (-.8, -1.), (-.30, -.60), (0., 0.), (.2, .2)])
def test_release_limits_and_convergence(target, expected):
  h, stop = HoldTransition(), StopResponse()
  tick(h, stop, 0)
  assert h.apply(0, -1.2, True) == -1.2
  for i in range(1, 11):
    tick(h, stop, i)
    if i % 2 == 0:
      value = h.apply(i, target, True)
      if i == 2:
        assert value == pytest.approx(expected)
  assert value == pytest.approx(target)


def test_retain_primes_without_shaping_and_skipped_send_invalidates():
  h, stop = HoldTransition(), StopResponse()
  for i in range(16):
    tick(h, stop, i)
    if i % 2 == 0:
      h.apply(i, stop.apply(-1.2, .4), True)
  tick(h, stop, 16, intent=GAP)
  assert stop.retain
  assert h.apply(16, stop.apply(-.6, .4), True) == -1.
  tick(h, stop, 17)
  tick(h, stop, 18)
  assert h.apply(18, stop.apply(-.6, .4), True) == pytest.approx(-.8)
  assert stop.previous == -.6
  for i in range(19, 23):
    tick(h, stop, i)
  assert h.apply(22, -.6, True) == -.6
  tick(h, stop, 24)
  assert h.apply(24, -.2, False) == -.2


@pytest.mark.parametrize("withdraw", [None, 3, 7, 15, 22])
@pytest.mark.parametrize("integral", [0., -2.])
def test_first_launch_and_cancellation_match_unshaped_packets(tmp_path, monkeypatch, withdraw, integral):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)

  def run(shape):
    ci = CarInterface(cp, sp)
    ci.update([(TICK, [])])
    state, ctrl = ci.CS.out, ci.CC
    state.canValid = state.standstill = True
    state.vEgo = state.vEgoRaw = ci.CS.lowspeed_source = 0.
    ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
    ctrl.gasalpha, ctrl.gasfactor, ctrl.windfactor = .4, .62, 1.
    ctrl.insight_braking = True
    ctrl.last_applied_brake = -1.23
    cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
    results = []
    try:
      for i in range(124):
        k = i // 2 - 2
        go = k >= 0 and (withdraw is None or k < withdraw)
        ctrl.insight_stop_intent = GO if go else STOP
        cc.actuators.longControlState = 'pid' if go else 'stopping'
        cc.actuators.accel = .55 if go else (-1.23 if k == -2 else -.66)
        if i == 4:
          ctrl.brake_pid.i = integral
        if not shape:
          ctrl.insight_hold.frame = -3
        out, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), NOW + i * TICK)
        if i % 2 == 0:
          data, = [buf for addr, buf, bus in frames if addr == 0x1df and bus == 1]
          wire = (int.from_bytes(data[3:5], 'big', signed=True) >> 5) * .01
          assert abs(out.accel - wire) <= .005001
          results.append((data, ctrl.accel, ctrl.brake_pid.i, ctrl.insight_braking))
          if k == -1:
            assert ctrl.accel == pytest.approx(-.66)
            assert out.accel == pytest.approx(-.945 if shape else -.66)
    finally:
      ctrl.finish_gas_learning()
    return results

  reference, trial = run(False), run(True)
  assert trial[1][0] != reference[1][0]
  assert trial[2:] == reference[2:]
  if withdraw is None:
    assert any(int.from_bytes(row[0][:2], "big", signed=True) > 0 for row in trial[2:])
  else:
    assert all(row[3] and int.from_bytes(row[0][:2], "big", signed=True) == -30000 for row in trial[2 + withdraw:])


def test_delayed_pair_cannot_transfer_previous_output():
  h, stop = HoldTransition(), StopResponse()
  tick(h, stop, 0)
  h.apply(0, -1.2, True)
  tick(h, stop, 1, now=NOW + 30_000_000)
  tick(h, stop, 2, now=NOW + 60_000_000)
  assert h.apply(2, -.6, True) == -.6
