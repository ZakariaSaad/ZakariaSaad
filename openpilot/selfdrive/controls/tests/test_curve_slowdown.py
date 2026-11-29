from unittest.mock import Mock

import pytest

from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.nrdr.tests.test_bosch_a_planner_wiring import cp
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner, LongitudinalPlanSource
from openpilot.selfdrive.controls.tests import test_upstream_longitudinal as helpers
from openpilot.selfdrive.controls.tests.test_predictive_accel_boost import model_message

isolated_params = helpers.isolated_params


@pytest.fixture(autouse=True)
def scc_vision_off(isolated_params):
  Params().put_bool("SmartCruiseControlVision", False, block=True)


@pytest.fixture(params=[True, False], ids=["mvl", "bosch_a_nrdr"])
def curve_drive(request, monkeypatch):
  Params().put_bool("AccelBoostSP", True, block=True)
  planner = LongitudinalPlanner(cp(mvl=request.param), custom.CarParamsSP.new_message(), init_v=20.)
  assert planner.use_bosch_a_nrdr == (not request.param)
  sm = helpers.Messages(model_message(accel=-0.25))
  sm["selfdriveState"].experimentalMode = True
  sm["selfdriveState"].personality = "standard"
  model = sm["modelV2"]
  model.position.t = [i * 0.25 for i in range(33)]
  model.orientationRate.z = [0.001] * 33
  model.velocity.x[24] = 30.  # The future model speed differs from vEgo (20 m/s).
  boost = Mock(wraps=planner.accel_boost_sp.update)
  monkeypatch.setattr(planner.accel_boost_sp, "update", boost)
  monkeypatch.setattr(planner.curve_speed, "update", Mock(wraps=planner.curve_speed.update))
  return planner, sm, boost


def check_model_candidate(planner, sm, boost, offset, *, scc_vision=False):
  calls = boost.call_count
  curve_calls = planner.curve_speed.update.call_count
  planner.update(sm)
  assert planner.curve_speed.update.call_count - curve_calls == (0 if scc_vision else 1)
  assert boost.call_count == calls + 1
  assert boost.call_args.args[1] == pytest.approx(sm["modelV2"].action.desiredAcceleration + offset)


def test_curve_approach_exit_and_boost(curve_drive):
  planner, sm, boost = curve_drive
  model = sm["modelV2"]
  for _ in range(30):
    check_model_candidate(planner, sm, boost, 0.)
  assert planner.accel_boost_sp.total_boost == pytest.approx(0.225)

  # A 3 m/s² prediction at exactly six seconds falls outside the donor's lookahead.
  model.orientationRate.z[24] = 0.1
  check_model_candidate(planner, sm, boost, 0.)
  model.position.t[24] = 5.9
  sm["vehicleParameters"].roll = 0.05  # Bank reduces the compensated value below 2.8 m/s².
  check_model_candidate(planner, sm, boost, 0.)
  sm["vehicleParameters"].roll = 0.
  for frame in range(1, 23):
    check_model_candidate(planner, sm, boost, -min(frame * 0.025, 0.5))
  assert planner.accel_boost_sp.total_boost == 0.  # PAB tapers against the adjusted -0.75 candidate.
  assert planner.mpc.source == LongitudinalPlanSource.e2e

  model.orientationRate.z[24] = 0.001
  for frame in range(1, 23):
    check_model_candidate(planner, sm, boost, min(frame * 0.025 - 0.5, 0.))
  assert planner.accel_boost_sp.total_boost == pytest.approx(0.225)


def test_planner_resets_before_evaluating_current_prediction(curve_drive):
  planner, sm, boost = curve_drive
  sm["modelV2"].orientationRate.z[20] = -0.16
  for field, name, value in [("controlsState", "longControlState", "off"), ("carState", "vCruise", V_CRUISE_UNSET)]:
    for _ in range(25):
      planner.update(sm)
    assert planner.accel_boost_sp.boost == pytest.approx(0.25)
    original = getattr(sm[field], name)
    setattr(sm[field], name, value)
    for _ in range(2):
      check_model_candidate(planner, sm, boost, -0.025)
      assert planner.accel_boost_sp.boost == pytest.approx(0.01)
    setattr(sm[field], name, original)
    check_model_candidate(planner, sm, boost, -0.05)


def test_scc_vision_owns_curves_for_entire_setting_interval(curve_drive):
  planner, sm, boost = curve_drive
  vision = planner.scc.vision
  sm["modelV2"].orientationRate.z[20] = 0.16
  for frame in range(1, 6):
    check_model_candidate(planner, sm, boost, -frame * 0.025)
  Params().put_bool("SmartCruiseControlVision", True, block=True)
  vision.frame = 0  # Read the new setting on this update.
  check_model_candidate(planner, sm, boost, 0., scc_vision=True)
  # The single sharp future sample does not cross SCC Vision's 97th-percentile threshold.
  check_model_candidate(planner, sm, boost, 0., scc_vision=True)
  assert vision.enabled and not vision.is_active
  sm["modelV2"].orientationRate.z = [0.16] * 33
  check_model_candidate(planner, sm, boost, 0., scc_vision=True)
  assert vision.is_active and planner.source == custom.LongitudinalPlanSP.LongitudinalPlanSource.sccVision
  sm["carControl"].enabled = False
  check_model_candidate(planner, sm, boost, 0., scc_vision=True)
  assert vision.enabled and not vision.is_enabled
  sm["carControl"].enabled = True
  Params().put_bool("SmartCruiseControlVision", False, block=True)
  vision.frame = 0
  check_model_candidate(planner, sm, boost, -0.025)
  assert not vision.enabled


def test_nrdr_acc_only_keeps_model_acceleration_and_stop_out_of_arbitration():
  planner = LongitudinalPlanner(cp(), custom.CarParamsSP.new_message(), init_v=20.)
  sm = helpers.Messages(model_message(accel=-2.))
  sm["modelV2"].orientationRate.z = [0.16] * 33
  sm["modelV2"].action.shouldStop = True
  for experimental in (False, True, False):
    sm["selfdriveState"].experimentalMode = experimental
    planner.update(sm)
    assert (planner.mpc.source == LongitudinalPlanSource.e2e) == experimental
    assert planner.output_should_stop == experimental


def test_mvl_learned_boost_waits_for_curve_offset_to_release():
  Params().put_bool("AccelBoostSP", False, block=True)
  planner = helpers.planner()
  sm = helpers.Messages(model_message(accel=-0.25))
  planner.update(sm)
  sm["carState"].gasPressed = True
  for _ in range(20):
    planner.update(sm)
  learned = planner.accel_boost.total_boost
  assert learned > 0.
  assert planner.output_a_target == pytest.approx(-0.25 + learned)
  for yaw, offset in [(0.16, -0.025), (0.16, -0.05), (0.001, -0.025)]:
    sm["modelV2"].orientationRate.z = [yaw] * 33
    planner.update(sm)
    assert planner.output_a_target == pytest.approx(-0.25 + offset)
    assert planner.accel_boost.total_boost == learned
  planner.update(sm)
  assert planner.output_a_target == pytest.approx(-0.25 + learned)


def test_stock_acc_keeps_model_candidate_unchanged_on_curve(monkeypatch):
  planner = helpers.planner(openpilot_long=False)
  curve_update = Mock(wraps=planner.curve_speed.update)
  monkeypatch.setattr(planner.curve_speed, "update", curve_update)
  sm = helpers.Messages(model_message(accel=-1.))
  sm["modelV2"].orientationRate.z = [0.16] * 33
  for _ in range(25):
    planner.update(sm)
    assert planner.mpc.source == LongitudinalPlanSource.e2e
    assert planner.output_a_target == pytest.approx(-1.)
  curve_update.assert_not_called()
