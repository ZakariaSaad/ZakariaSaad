"""Personality boost through the branch's model publishers and longitudinal planner."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from openpilot.cereal import log, messaging
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.tests import test_upstream_longitudinal as helpers
from openpilot.selfdrive.modeld import fill_model_msg as native_publish
from openpilot.selfdrive.modeld.parse_model_outputs import Parser as NativeParser
from openpilot.sunnypilot.modeld_v2 import fill_model_msg as ordinary_publish
from openpilot.sunnypilot.modeld_v2.constants import Meta, ModelConstants, Plan
from openpilot.sunnypilot.modeld_v2.parse_model_outputs import Parser as OrdinaryParser

isolated_params = helpers.isolated_params


def model_message(kind='native', *, accel=0., speed=20., brake=.05, gas=.3):
  fixtures = Path(__file__).resolve().parents[2] / 'navigation/tests/fixtures/nav_models.json'
  signature = next(model for model in json.loads(fixtures.read_text())['models']
                   if model['tag'] == 'big-nav-model-integration-1d18c42e')
  output = next(item for item in signature['outputs'] if item['name'] == 'outputs')
  raw = np.zeros(tuple(output['shape']), dtype=np.float32)
  slices = {name: slice(bounds['start'], bounds['stop'], bounds['step']) for name, bounds in signature['output_slices'].items()}
  parser = NativeParser() if kind == 'native' else OrdinaryParser()
  parsed = parser.parse_outputs({name: raw[:, bounds].copy() for name, bounds in slices.items()})
  parsed['plan'][0, :, Plan.POSITION] = np.column_stack((np.asarray(ModelConstants.T_IDXS) * speed, np.zeros((33, 2))))
  parsed['plan'][0, :, Plan.VELOCITY] = [speed, 0., 0.]
  parsed['plan'][0, :, Plan.ORIENTATION_RATE] = [0., 0., .01]
  parsed['meta'][0, Meta.BRAKE_PRESS] = brake
  parsed['meta'][0, Meta.GAS_PRESS] = gas
  action = log.ModelDataV2.Action(desiredAcceleration=accel, desiredCurvature=0., shouldStop=False)
  model = messaging.new_message('modelV2')
  if kind == 'native':
    native_publish.fill_model_msg(model, parsed, action, native_publish.PublishState(), 1, 1, 1, 0., 0, 0., True)
  else:
    ordinary_publish.fill_model_msg(messaging.new_message('drivingModelData'), model, parsed, action,
                                   ordinary_publish.PublishState(), 1, 1, 1, 0., 0, 0., True, Meta)
  model.modelV2.big = kind == 'native'
  return model.modelV2


@pytest.mark.parametrize('personality,bias,gain', [('relaxed', 0., 0.), ('standard', .15, .1), ('aggressive', .3, .2)])
@pytest.mark.parametrize('kind', ['native', 'ordinary'])
@pytest.mark.parametrize('live_gas', [False, True])
def test_single_personality_boost_and_published_delta(personality, bias, gain, kind, live_gas):
  # An upgraded device can have the old switch saved until manager first clears keys.
  Path(Params().get_param_path('AccelBoostSP')).write_bytes(b'1')
  planner = helpers.planner(live_gas=live_gas)
  planner.accel_boost.update = Mock(wraps=planner.accel_boost.update)
  sm = helpers.Messages(model_message(kind, accel=.2, speed=22.))
  sm['selfdriveState'].personality = personality
  for frame in range(1, 81):
    sm['carState'].gasPressed = 10 < frame < 50
    planner.update(sm)
    assert planner.accel_boost.update.call_count == frame
    assert planner.model_accel_boost == pytest.approx(.2 * gain + bias * (1. - (20 / 21) ** frame))
  sent = {}
  planner.publish(sm, SimpleNamespace(send=lambda name, value: sent.update({name: value})))
  plan = sent['longitudinalPlan'].longitudinalPlan
  assert plan.accelBoost == pytest.approx(planner.model_accel_boost)
  assert plan.aTarget == pytest.approx(.2 + planner.model_accel_boost)


def test_plan_horizon_and_braking_gates():
  boost = AccelBoost()
  sm = helpers.Messages(model_message(speed=22.))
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

  planner = helpers.planner(openpilot_long=openpilot_long)
  sm = helpers.Messages(model_message(accel=.2, speed=22.))
  sm['selfdriveState'].personality = 'standard'
  for _ in range(80):
    planner.update(sm)
  assert planner.model_accel_boost > .16
  # The donor's stock advisory reset follows selfdriveState.enabled; Alpha Long uses longControlState.
  if openpilot_long:
    sm['controlsState'].longControlState = 'off'
  else:
    sm['selfdriveState'].enabled = False
  planner.update(sm)
  first_frame = .2 * .1 + .15 / 21
  assert planner.model_accel_boost == pytest.approx(first_frame)
  sm['selfdriveState'].enabled = True
  sm['controlsState'].longControlState = 'pid'
  planner.update(sm)
  assert planner.model_accel_boost > first_frame
  sm['carState'].vCruise = V_CRUISE_UNSET
  planner.update(sm)
  assert planner.model_accel_boost == pytest.approx(first_frame)
