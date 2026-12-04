"""Run current planners and controllers against the frozen pre-import MPC and PID."""
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib import longitudinal_planner
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.tests import test_upstream_longitudinal as helpers
from openpilot.selfdrive.controls.tests.test_predictive_accel_boost import model_message
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD

isolated_params = helpers.isolated_params


def load_fixture(name):
  path = Path(__file__).with_name("fixtures") / name
  module = ModuleType("pinned_" + name.replace(".", "_"))
  module.__file__ = str(path)
  exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
  return module


@pytest.fixture(params=[
  (HONDA.HONDA_INSIGHT, True, False),
  (HONDA.HONDA_INSIGHT, True, True),
  (HONDA.HONDA_INSIGHT, False, False),
  (HONDA.HONDA_CIVIC, False, False),
  (HONDA.HONDA_CIVIC_2022, False, False),
  (HONDA.HONDA_ACCORD_11G, False, False),
  (HONDA.ACURA_MDX_4G, False, False),
  (TOYOTA.TOYOTA_RAV4_TSS2, False, False),
])
def car_params(request):
  candidate, alpha, live_gas = request.param
  fingerprint = gen_empty_fingerprint()
  interface = interfaces[candidate]
  cp = interface.get_params(candidate, fingerprint, [], alpha, False, False)
  sp = interface.get_params_sp(cp, candidate, fingerprint, [], alpha, False, False)
  setup_interfaces(interface, cp, sp, [{"HondaLiveLearningGas": live_gas}])
  return cp, sp


def test_controller_matches_pre_import_through_state_transitions(car_params):
  actual = LongControl(*car_params)
  reference = load_fixture("longcontrol_baseline.py.txt").LongControl(*car_params)
  for frame in range(240):
    active = 10 <= frame < 210
    stopping = 80 <= frame < 160
    speed = max(0.0, 8.0 - (frame - 50) * 0.12)
    cs = structs.CarState(vEgo=speed, aEgo=math.sin(frame / 7) * 0.3, standstill=speed == 0.0,
                          brakePressed=120 <= frame < 130, gasPressed=frame >= 210)
    cs.cruiseState.standstill = 145 <= frame < 155
    target = -0.8 if stopping else 0.5 * math.sin(frame / 12)
    args = (active, cs, target, stopping, (-3.5, 2.0))
    assert actual.update(*args) == reference.update(*args)
    assert actual.long_control_state == reference.long_control_state
    assert (actual.pid.p, actual.pid.i, actual.pid.f) == (reference.pid.p, reference.pid.i, reference.pid.f)


def test_planner_without_model_leads_matches_pre_import_mpc(car_params, monkeypatch):
  actual = longitudinal_planner.LongitudinalPlanner(*car_params, init_v=20.)
  with monkeypatch.context() as context:
    context.setattr(longitudinal_planner, "LongitudinalMpc", load_fixture("baseline_long_mpc_d0d58d284.py.txt").LongitudinalMpc)
    reference = longitudinal_planner.LongitudinalPlanner(*car_params, init_v=20.)
  # The frozen MPC takes radarState only. Compare the radar-only path on identical inputs.
  original_update = reference.mpc.update
  reference.mpc.update = lambda model, radarstate, personality: original_update(radarstate, personality=personality)
  sm = helpers.Messages(model_message())
  sm["modelV2"].leadsV3 = []
  cs, md = sm["carState"], sm["modelV2"]
  for frame in range(80):
    md.action.desiredAcceleration = -1.8 if 25 <= frame < 45 else 0.7
    md.action.shouldStop = 45 <= frame < 60
    cs.standstill = 48 <= frame < 60
    cs.vEgo = 0.0 if cs.standstill else 0.2 if 45 <= frame < 48 else 0.8 if 60 <= frame < 65 else 20.0
    cs.aEgo = -0.2 if frame < 60 else 0.3
    cs.gasPressed = 65 <= frame < 70
    sm["selfdriveState"].enabled = frame not in (0, 1, 76, 77)
    sm["controlsState"].longControlState = "pid" if sm["selfdriveState"].enabled else "off"
    for i, lead in enumerate((sm["radarState"].leadOne, sm["radarState"].leadTwo)):
      lead.present, lead.modelProb, lead.aLeadTau = True, 0.95, 1.5
      lead.dRel = i + (5.0 if cs.standstill else 12.0 if frame >= 25 else 40.0)
      lead.vLead = lead.vLeadK = 0.0 if cs.standstill else 12.0
      lead.aLeadK = -1.0 if frame < 60 else 0.5
    actual.update(sm)
    reference.update(sm)
    for name in ("output_a_target", "output_should_stop", "a_cruise", "fcw"):
      assert getattr(actual, name) == getattr(reference, name), (frame, name)
    assert actual.mpc.source == reference.mpc.source
    np.testing.assert_array_equal(actual.mpc.x_sol, reference.mpc.x_sol)


def test_saved_and_replayed_fourth_personality_use_relaxed():
  selfdrived = SelfdriveD.__new__(SelfdriveD)
  selfdrived.params = Params()
  selfdrived.params.put("LongitudinalPersonality", 3, block=True)
  assert selfdrived.read_personality() == 2
  assert selfdrived.params.get("LongitudinalPersonality") == 2

  historical, current = helpers.planner(), helpers.planner()
  sm = helpers.Messages(model_message())
  sm["selfdriveState"].personality = "econ"
  historical.update(sm)
  sm["selfdriveState"].personality = "relaxed"
  current.update(sm)
  np.testing.assert_array_equal(historical.mpc.params, current.mpc.params)
  np.testing.assert_array_equal(historical.mpc.x_sol, current.mpc.x_sol)
