"""Insight longitudinal planning with real modelV2 / radarState messages and the native MPC."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, HondaFlags
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from openpilot.cereal import log, messaging
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib import longitudinal_planner
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner, LongitudinalPlanSource
from openpilot.selfdrive.controls.radard import KalmanParams, Track
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.test.longitudinal_maneuvers.maneuver import Maneuver


class Messages(dict):
  def __init__(self, model, *, speed=20., enabled=True):
    services = ('radarState', 'controlsState', 'carState', 'carControl', 'selfdriveState',
                'carStateSP', 'liveMapDataSP', 'gpsLocationExternal', 'gpsLocation', 'vehicleParameters')
    super().__init__((name, getattr(messaging.new_message(name), name)) for name in services)
    self['modelV2'] = model
    self['carState'].vEgo = speed
    self['carState'].vCruise = self['carState'].vCruiseCluster = 100.
    self['carState'].standstill = speed < .01
    self['selfdriveState'].personality = 'relaxed'
    self['selfdriveState'].enabled = enabled
    self['carControl'].enabled = enabled
    self['controlsState'].longControlState = 'pid' if enabled else 'off'
    self.valid = dict.fromkeys(self, True)
    self.updated = dict.fromkeys(self, True)
    self.logMonoTime = dict.fromkeys(self, 0)
    self.recv_frame = dict.fromkeys(self, 1)

  def all_checks(self, service_list=None):
    return True


def model_message(accel=0., *, speed=20.):
  model = log.ModelDataV2()
  model.init("leadsV3", 2)
  model.position.t = [float(t) for t in ModelConstants.T_IDXS]
  model.position.x = [float(t * speed) for t in ModelConstants.T_IDXS]
  model.velocity.x = [speed] * len(ModelConstants.T_IDXS)
  model.orientationRate.z = [.01] * len(ModelConstants.T_IDXS)
  model.action.desiredAcceleration = accel
  return model


def planner(*, speed=20., openpilot_long=True, live_gas=True):
  fingerprint = gen_empty_fingerprint()
  cp = CarInterface.get_params(CAR.HONDA_INSIGHT, fingerprint, [], openpilot_long, False, False)
  cp_sp = CarInterface.get_params_sp(cp, CAR.HONDA_INSIGHT, fingerprint, [], openpilot_long, False, False)
  setup_interfaces(CarInterface, cp, cp_sp, [{"HondaLiveLearningGas": str(int(live_gas))}])
  assert cp.openpilotLongitudinalControl == openpilot_long
  assert cp.longitudinalActuatorDelay == .25
  assert bool(cp.flags & HondaFlags.MVL_LONGITUDINAL) == (openpilot_long and live_gas)
  return LongitudinalPlanner(cp, cp_sp, init_v=speed)


@pytest.fixture(autouse=True)
def isolated_params(tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path / 'params'))


def test_model_acceleration_cannot_bypass_cruise_or_radar_candidate():
  sm = Messages(model_message(100.))
  control = planner()
  for _ in range(20):
    control.update(sm)
    assert control.mpc.source != LongitudinalPlanSource.e2e
    assert control.output_a_target <= control.a_cruise
    assert ACCEL_MIN <= control.output_a_target <= ACCEL_MAX
  sm['modelV2'] = model_message(-100.)
  control.update(sm)
  assert control.output_a_target == ACCEL_MIN


def test_stock_longitudinal_mpc_uses_measured_state():
  sm = Messages(model_message(0.))
  sm['carState'].aEgo = -.7
  control = planner(openpilot_long=False)
  original = control.mpc.set_cur_state
  control.mpc.set_cur_state = Mock(wraps=original)
  control.update(sm)
  control.mpc.set_cur_state.assert_called_once_with(sm['carState'].vEgo, sm['carState'].aEgo)


def test_planner_publication_keeps_braking_and_model_timestamps():
  sm = Messages(model_message(-3.))
  sm.logMonoTime['modelV2'] = 12345
  control = planner()
  control.update(sm)
  published = {}
  control.publish(sm, SimpleNamespace(send=lambda name, value: published.update({name: value})))
  result = published['longitudinalPlan'].longitudinalPlan
  assert result.modelMonoTime == 12345
  assert result.allowBrake
  assert result.aTarget == pytest.approx(-3.)
  assert np.isfinite(result.accels).all()
  assert np.isfinite(result.speeds).all()
  assert np.isfinite(result.jerks).all()


@pytest.mark.parametrize('alpha,live', [(False, False), (True, False), (True, True)])
def test_stop_clears_and_reasserts_on_first_frame(alpha, live):
  control = planner(speed=.2, openpilot_long=alpha, live_gas=live)
  sm = Messages(model_message(1., speed=.2), speed=.2)
  # Allow cruise and MPC to clear their independent stop votes at crawl.
  for _ in range(20):
    control.update(sm)
  assert not control.output_should_stop
  for vote in (True, False, True, True, False, False, False):
    sm['modelV2'].action.shouldStop = vote
    control.update(sm)
    assert control.output_should_stop == vote
  # Once a lead requires a stop, a clear model alone must not release.
  lead = sm['radarState'].leadOne
  lead.present = True
  lead.dRel = 1.
  lead.aLeadTau = 1.5
  # The reference MPC reaches the stop threshold on the fourth update after this cut-in.
  for expected in (False, False, False, True, True):
    control.update(sm)
    assert control.output_should_stop == expected
  assert control.output_a_target < 0.


@pytest.mark.parametrize('alpha', [True, False])
def test_mpc_sampling_delay_and_cruise_transient(alpha):
  control = planner(openpilot_long=alpha)
  sm = Messages(model_message(-2.))
  with patch.object(longitudinal_planner, 'get_accel_from_plan', wraps=longitudinal_planner.get_accel_from_plan) as sample:
    control.update(sm)
    assert sample.call_args.kwargs['action_t'] == .25 + DT_MDL
  assert control.a_cruise > 0.
  # A change in demand is limited around the previous cruise demand, using raw vEgo.
  prior = control.a_cruise
  sm['carState'].vEgo = 10.
  sm['controlsState'].forceDecel = True
  control.update(sm)
  assert control.a_cruise == pytest.approx(prior - 1.2 * DT_MDL)
  for _ in range(25):
    control.update(sm)
  assert control.a_cruise == -.5


def test_other_honda_keeps_master_debounce_and_forced_deceleration():
  cp = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
  sp = CarInterface.get_non_essential_params_sp(cp, CAR.HONDA_CIVIC)
  control = LongitudinalPlanner(cp, sp, init_v=20.)
  sm = Messages(model_message(1.))
  sm['controlsState'].forceDecel = True
  for _ in range(50):
    control.update(sm)
  assert control.a_cruise == -1.2
  for vote, held in [(True, True), (False, True), (False, False)]:
    sm['modelV2'].action.shouldStop = vote
    control.update(sm)
    assert control.output_should_stop == held


@pytest.mark.parametrize('personality,bias,gain', [('relaxed', 0., 0.), ('standard', .15, .1), ('aggressive', .3, .2)])
@pytest.mark.parametrize('live_gas', [False, True])
def test_single_personality_boost_and_published_delta(personality, bias, gain, live_gas):
  # An upgraded device can have the old switch saved until manager first clears keys.
  Path(Params().get_param_path('AccelBoostSP')).write_bytes(b'1')
  control = planner(live_gas=live_gas)
  control.accel_boost.update = Mock(wraps=control.accel_boost.update)
  sm = Messages(model_message(accel=.2, speed=22.))
  sm['selfdriveState'].personality = personality
  for frame in range(1, 81):
    sm['carState'].gasPressed = 10 < frame < 50
    control.update(sm)
    assert control.accel_boost.update.call_count == frame
    assert control.model_accel_boost == pytest.approx(.2 * gain + bias * (1. - (20 / 21) ** frame))
  sent = {}
  control.publish(sm, SimpleNamespace(send=lambda name, value: sent.update({name: value})))
  plan = sent['longitudinalPlan'].longitudinalPlan
  assert plan.deprecated.accelBoost == pytest.approx(control.model_accel_boost)
  assert plan.aTarget == pytest.approx(.2 + control.model_accel_boost)


def test_plan_horizon_and_braking_gates():
  boost = AccelBoost()
  sm = Messages(model_message(speed=22.))
  sm['selfdriveState'].personality = 'aggressive'
  for _ in range(100):
    boost.update(sm, 1., 0.)
  # A negative model candidate gets the bias but no proportional gain.
  assert boost.update(sm, -1., 0.) == pytest.approx(-1. + boost.bias_filter.x)
  assert boost.update(sm, 1., -.025) == 1.
  assert boost.bias_filter.x == 0.
  boost.reset()
  assert not boost.plan_ahead_filter.initialized
  sm['modelV2'].position.x = []
  assert boost.update(sm, 1., 0.) == 1.
  assert boost.plan_ahead_filter.x == -.5


@pytest.mark.parametrize('openpilot_long', [True, False], ids=['alpha_long', 'stock_acc'])
def test_planner_resets_boost_before_consuming_next_prediction(openpilot_long):
  from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET

  control = planner(openpilot_long=openpilot_long)
  sm = Messages(model_message(accel=.2, speed=22.))
  sm['selfdriveState'].personality = 'standard'
  for _ in range(80):
    control.update(sm)
  assert control.model_accel_boost > .16
  # The donor's stock advisory reset follows selfdriveState.enabled; Alpha Long uses longControlState.
  if openpilot_long:
    sm['controlsState'].longControlState = 'off'
  else:
    sm['selfdriveState'].enabled = False
  control.update(sm)
  first_frame = .2 * .1 + .15 / 21
  assert control.model_accel_boost == pytest.approx(first_frame)
  sm['selfdriveState'].enabled = True
  sm['controlsState'].longControlState = 'pid'
  control.update(sm)
  assert control.model_accel_boost > first_frame
  sm['carState'].vCruise = V_CRUISE_UNSET
  control.update(sm)
  assert control.model_accel_boost == pytest.approx(first_frame)


def test_historical_personality_maps_to_relaxed():
  control = planner()
  sm = Messages(model_message(.25, speed=22.))
  sm["selfdriveState"].personality = 3
  control.update(sm)
  assert control.model_accel_boost == 0.
  np.testing.assert_array_equal(control.mpc.params[:, 4], 1.45)


def test_second_lead_still_limits_accel_without_changing_insight_hud():
  control = planner()
  sm = Messages(model_message(1.))
  lead = sm['radarState'].leadTwo
  lead.present = True
  lead.dRel = 24.
  lead.vLead = 12.
  lead.aLeadTau = 1.5
  for _ in range(8):
    control.update(sm)
  published = {}
  control.publish(sm, SimpleNamespace(send=lambda name, value: published.update({name: value})))
  result = published['longitudinalPlan'].longitudinalPlan
  assert result.longitudinalPlanSource == LongitudinalPlanSource.lead1
  assert result.aTarget < 0.
  assert not result.hasLead


@pytest.mark.parametrize("live_gas", [False, True])
def test_relaxed_insight_hard_braking_with_optimistic_model(live_gas):
  # The general maneuver suite uses a Civic. Exercise the same 30 m/s emergency
  # stop with the Insight planner and an incorrect +2 m/s² lead prediction.
  m = Maneuver("Insight hard braking", duration=31., initial_speed=30., initial_distance_lead=80.,
               lead_relevancy=True, speed_lead_values=[30., 30., 0.], breakpoints=[0., 15., 21.],
               model_speed_lead_values=[30., 30., 30. + 2. * 31.], model_breakpoints=[0., 15., 46.],
               cruise_values=[30., 30., 30.], personality=log.LongitudinalPersonality.relaxed)
  m.planner = planner(speed=30., live_gas=live_gas)
  m.track = Track(0, 30., KalmanParams(DT_MDL))
  for i in range(len(m.t) - 1):
    m._step(i)
    assert m.planner.mpc.solution_status == 0
    assert ACCEL_MIN <= m.planner.output_a_target <= ACCEL_MAX
    assert m.planner.model_accel_boost == 0.
  assert np.min(m.x_lead[:len(m.t)] - m.x_ego) >= .4
  assert m.v_ego[-1] == 0.
