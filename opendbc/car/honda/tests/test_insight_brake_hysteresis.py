import unittest

from opendbc.car.honda.nidec_long_helpers import (INSIGHT_BRAKE_FORCE_ON, INSIGHT_BRAKE_FORCE_RELEASE,
                                                  governing_set_speed, nidec_set_speed_governed, update_insight_braking)


class TestInsightBrakeHysteresis(unittest.TestCase):
  def test_enter_release_hold(self):
    b = False
    for force, want in [(0.3, False), (-0.05, False), (-0.12, False), (-0.121, True), (-0.05, True), (-0.021, True),
                        (-0.02, True), (-0.019, False), (-0.05, False), (0.1, False)]:
      b = update_insight_braking(b, force, True)
      self.assertEqual(b, want, force)
    self.assertLess(INSIGHT_BRAKE_FORCE_ON, INSIGHT_BRAKE_FORCE_RELEASE)

  def test_reset_when_not_active(self):
    self.assertFalse(update_insight_braking(True, -1.0, False))
    self.assertFalse(update_insight_braking(False, -1.0, False))

  def test_set_speed_fallback(self):
    self.assertEqual(governing_set_speed(0.0, 25.0), 25.0)
    self.assertEqual(governing_set_speed(30.0, 25.0), 30.0)
    # cruiseState.speed 0 used to make the guard always true; with setSpeed 25 it is true only near the set speed
    self.assertTrue(nidec_set_speed_governed(24.0, governing_set_speed(0.0, 25.0)))
    self.assertFalse(nidec_set_speed_governed(15.0, governing_set_speed(0.0, 25.0)))


if __name__ == "__main__":
  unittest.main()


def test_insight_coast_log_events_only():
  from opendbc.car.honda.nidec_long_helpers import InsightCoastLog
  log = InsightCoastLog()
  parts = (-0.05, 0.10, -0.20, 0.08)
  assert log.update(0, True, False, 0.10, 20.0, 25.0, parts) is None  # gas
  msg = log.update(2, True, False, -0.05, 20.0, 25.0, parts)
  assert msg.startswith("INSIGHT_COAST enter") and "hill=-0.200" in msg
  assert log.update(4, True, False, -0.08, 20.0, 25.0, parts) is None  # still coasting: no log
  msg = log.update(52, True, True, -0.13, 20.0, 25.0, parts)
  assert "exit reason=brake" in msg and "dur=0.50s" in msg and "min_force=-0.080" in msg
  assert log.update(54, True, True, -0.13, 20.0, 25.0, parts) is None  # braking is not coast
  assert log.update(56, False, False, -0.05, 20.0, 25.0, parts) is None  # long inactive is not coast


def _wind_controller(tmp_path, monkeypatch, car):
  from unittest.mock import Mock
  from opendbc.car import gen_empty_fingerprint, structs
  from opendbc.car.honda.interface import CarInterface
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path / 'params'))
  fp = gen_empty_fingerprint()
  cp = CarInterface.get_params(car, fp, [], False, False, False)
  sp = CarInterface.get_params_sp(cp, car, fp, [], False, False, False)
  cp.openpilotLongitudinalControl = True
  ci = CarInterface(cp, sp)
  ci.CC.param_writer.put_many = Mock()
  return ci, structs


def _run_wind(ci, structs, error, ticks):
  state, _ = ci.update([])
  state.canValid, state.standstill = True, False
  state.vEgo, state.aEgo = 15., -error
  state.cruiseState.speed = 30.
  command = structs.CarControl.new_message(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
  command.actuators.longControlState = 'pid'
  command.actuators.accel = 0.5
  for _ in range(ticks):
    ci.apply(command.as_reader(), structs.CarControlSP(), 0)
  return ci.CC.windfactor


def test_insight_wind_constants():
  from opendbc.car.honda.carcontroller import INSIGHT_WIND_BOUNDS, INSIGHT_WIND_LEARN_SPEED
  assert INSIGHT_WIND_LEARN_SPEED == 3000
  assert INSIGHT_WIND_BOUNDS == (0.5, 1.5)


def test_insight_windfactor_clipped_to_new_bounds(tmp_path, monkeypatch):
  from opendbc.car.honda.values import CAR
  ci, structs = _wind_controller(tmp_path, monkeypatch, CAR.HONDA_INSIGHT)
  ci.CC.windfactor = 1.4999
  assert _run_wind(ci, structs, 1.0, 300) <= 1.5 + 1e-9  # old clip would have let it climb past 1.5
  assert ci.CC.windfactor > 1.4999
  ci.CC.windfactor = 0.3  # below the new floor: first learning tick clips up to it
  assert _run_wind(ci, structs, -1.0, 5) >= 0.5 - 1e-9


def test_insight_wind_step_after_actuator_delay(tmp_path, monkeypatch):
  from opendbc.car.honda.values import CAR
  ci, structs = _wind_controller(tmp_path, monkeypatch, CAR.HONDA_INSIGHT)
  ci.CC.windfactor = 1.0
  before = _run_wind(ci, structs, 0., 32)
  after = _run_wind(ci, structs, 1.0, 1)
  # Interpolate the specified drag at 15 m/s and apply one Insight wind update.
  drag = 0.049 + (0.136 - 0.049) * (15. - 13.4) / (22.4 - 13.4)
  assert abs(after / before - (1. + drag / 3000.)) < 1e-12
