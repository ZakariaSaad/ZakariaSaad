import pytest

from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalPlanSource
from openpilot.selfdrive.controls.tests.test_insight_planner import model_message
from openpilot.selfdrive.controls.tests.test_insight_planner import Messages, planner


def apply_boost(boost, sm, model_accel, curve):
  return boost.limit_approach_boost(sm, model_accel, boost.update(sm, model_accel, curve))


def approaching(speed=2.0, unboosted=-0.01, accel=-0.2):
  sm = Messages(model_message(speed=8., accel=unboosted), speed=speed)
  sm['selfdriveState'].personality = 'aggressive'
  sm['carControl'].longActive = True
  sm['carState'].aEgo = accel
  boost = AccelBoost(openpilot_longitudinal=True)
  sm['carState'].vEgo = 3.
  apply_boost(boost, sm, unboosted, 0.)
  sm['carState'].vEgo = speed
  for _ in range(100):
    apply_boost(boost, sm, unboosted, 0.)
  assert boost.bias_filter.x > .29
  return sm, boost


@pytest.mark.parametrize('unboosted', [-.5, -.01, 0.])
def test_only_additive_boost_is_suppressed_at_inclusive_limit(unboosted):
  sm, boost = approaching(unboosted=unboosted)
  # Float32 carState stores the nearest representable speed below the 5 mph limit.
  sm['carState'].vEgo = 5.0 * CV.MPH_TO_MS
  assert apply_boost(boost, sm, unboosted, 0.) == unboosted
  sm['modelV2'].action.desiredAcceleration = .01
  assert apply_boost(boost, sm, .01, 0.) == pytest.approx(.012 + boost.bias_filter.x)


@pytest.mark.parametrize('service,field,value', [
  ('carState', 'gasPressed', True), ('carState', 'brakePressed', True),
  ('carControl', 'longActive', False),
  ('carState', 'vEgo', 5.001 * CV.MPH_TO_MS),
])
def test_existing_boost_outside_approach_and_on_override(service, field, value):
  sm, boost = approaching()
  setattr(sm[service], field, value)
  assert apply_boost(boost, sm, -.01, 0.) == pytest.approx(-.01 + boost.bias_filter.x)


def test_curve_offset_still_resets_bias_then_recovers_normally():
  sm, boost = approaching()
  sm['modelV2'].action.desiredAcceleration = .1
  assert apply_boost(boost, sm, -.15, -.25) == -.15
  assert boost.bias_filter.x == 0.
  assert apply_boost(boost, sm, .1, 0.) == pytest.approx(.12 + .3 / 21)


@pytest.mark.parametrize('live_gas', [False, True])
def test_final_target_and_independent_model_stop_vote(live_gas, tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path))
  sm, _ = approaching()
  sm['modelV2'].action.shouldStop = True
  control = planner(speed=2., live_gas=live_gas)
  sm['carState'].vEgo = 3.
  control.update(sm)
  sm['carState'].vEgo = 2.
  for _ in range(70):
    control.update(sm)
  assert control.output_a_target == pytest.approx(-.01)
  assert control.model_accel_boost == 0.
  assert control.output_should_stop
  assert control.mpc.source == LongitudinalPlanSource.e2e

  # The same native planner may request positive acceleration while the model still votes to stop.
  sm['modelV2'].action.desiredAcceleration = .1
  control.update(sm)
  assert control.output_a_target > .1
  assert control.output_should_stop


def test_stock_acc_keeps_advisory_model_boost_even_if_long_active(tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path))
  sm, _ = approaching()
  control = planner(speed=2., openpilot_long=False)
  for _ in range(100):
    control.update(sm)
  assert sm['carControl'].longActive
  assert control.model_accel_boost > .29


@pytest.mark.parametrize('reset', ['standstill', 'positive_model', 'gasPressed', 'brakePressed', 'disengage', 'planner_reset'])
def test_established_approach_survives_acceleration_until_release(reset):
  sm, boost = approaching()
  sm['carState'].aEgo = .5
  assert apply_boost(boost, sm, -.01, 0.) == -.01
  if reset == 'planner_reset':
    boost.reset()
  else:
    if reset == 'disengage':
      sm['carControl'].longActive = False
    elif reset == 'positive_model':
      sm['modelV2'].action.desiredAcceleration = .1
    else:
      setattr(sm['carState'], reset, True)
    model = sm['modelV2'].action.desiredAcceleration
    result = apply_boost(boost, sm, model, 0.)
    if reset == 'standstill':
      assert result == model
    else:
      assert result > model
    sm['carControl'].longActive = True
    sm['modelV2'].action.desiredAcceleration = -.01
    sm['carState'].standstill = sm['carState'].gasPressed = sm['carState'].brakePressed = False
  # A reset clears the approach latch, but a fresh deceleration is still protected.
  sm['carState'].aEgo = -.1
  assert not boost.decelerating_approach
  assert apply_boost(boost, sm, -.01, 0.) == -.01
  sm['modelV2'].action.desiredAcceleration = 0.
  assert apply_boost(boost, sm, 0., 0.) > 0.


def test_above_threshold_boosts_normally_and_arms_only_during_deceleration():
  sm, boost = approaching()
  sm['carState'].aEgo = .1
  sm['carState'].vEgo = 5.01 * CV.MPH_TO_MS
  assert apply_boost(boost, sm, -.01, 0.) > 0.
  sm['carState'].vEgo = 2.
  sm['carState'].aEgo = -.1
  assert not boost.decelerating_approach
  assert apply_boost(boost, sm, -.01, 0.) == -.01


def test_output_limit_preserves_next_mpc_and_reported_candidates(tmp_path, monkeypatch):
  from unittest.mock import Mock
  from types import SimpleNamespace

  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path))
  sm, _ = approaching()
  active = planner(speed=3.)
  baseline = planner(speed=3.)
  baseline.accel_boost.limit_approach_boost = lambda sm, model, boosted: boosted
  active.mpc.update = Mock(wraps=active.mpc.update)
  frames = 0
  report = {}
  publisher = SimpleNamespace(send=lambda name, message: report.update({name: getattr(message, name)}))
  for speed, measured, raw, pedal in [(3., -.5, -.01, False)] * 50 + [(1., .5, -.01, False)] * 20 + [
    (1., .5, .2, False), (1.5, .5, -.05, True), (5., .5, 1., False)]:
    sm['carState'].vEgo, sm['carState'].aEgo, sm['modelV2'].action.desiredAcceleration, sm['carState'].gasPressed = speed, measured, raw, pedal
    baseline.update(sm)
    active.update(sm)
    frames += 1
    assert active.mpc.update.call_count == frames
    assert active.planning_a_target == baseline.planning_a_target
    assert active.mpc.a_solution.tolist() == baseline.mpc.a_solution.tolist()
    assert active.output_should_stop == baseline.output_should_stop
    active.publish(sm, publisher)
    assert report['longitudinalPlan'].aTarget == pytest.approx(active.output_a_target)
    assert report['longitudinalPlanSP'].aTarget == pytest.approx(active.output_a_target)
    if speed == 1. and raw < 0.:
      assert active.output_a_target == pytest.approx(raw)
      assert report['longitudinalPlan'].deprecated.accelBoost == 0.
      assert report['longitudinalPlan'].longitudinalPlanSource == LongitudinalPlanSource.e2e
    else:
      assert active.output_a_target == baseline.output_a_target
      assert active.model_accel_boost == baseline.model_accel_boost


@pytest.mark.parametrize('speed,request_accel', [(0., -.176), (.6, -.103), (.84, -.003), (1.26, -.017), (5. * CV.MPH_TO_MS, -.239)])
def test_restart_preserves_negative_model_candidate(speed, request_accel, tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path))
  sm = Messages(model_message(speed=8., accel=.2), speed=speed)
  sm['selfdriveState'].personality = 'aggressive'
  sm['carControl'].longActive = True
  sm['carState'].aEgo = .3
  control = planner(speed=speed)
  for _ in range(100):
    control.update(sm)
  assert control.model_accel_boost > .29
  sm['modelV2'].action.desiredAcceleration = request_accel
  control.update(sm)
  assert control.accel_boost.bias_filter.x > .29
  assert control.model_accel_boost == 0.
  assert control.output_a_target <= sm['modelV2'].action.desiredAcceleration
  assert not control.accel_boost.decelerating_approach

  # Do not debounce or withhold the next genuine launch.
  sm['modelV2'].action.desiredAcceleration = .2
  control.update(sm)
  assert control.model_accel_boost > .29
