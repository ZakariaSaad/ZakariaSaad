"""Insight gain learning after the controller has encoded ACC_CONTROL."""
import pytest

from opendbc.car.honda.carcontroller import InsightGasFactorLearner, validated_gas_factor
from opendbc.car.honda.tests.test_bosch_wind_learning import _acc_tick, _insight
from opendbc.car.honda.tests.test_insight_low_speed import handoff  # noqa: F401


def sample(learner, index, factor=1., request=.5, measured=0., force=.5, valid=True, limited=False, word=272):
  return learner.update(index * 2, factor, request, measured, force, valid, limited, word)


@pytest.mark.parametrize("gap", [dict(valid=False), dict(limited=True), dict(word=None), dict(word=-30000),
                                  dict(word=-128), dict(word=-1), dict(word=0), dict(force=0.), None])
def test_delay_restarts(gap):
  learner = InsightGasFactorLearner(.25)
  for i in range(13):
    assert sample(learner, i) == 1.
  if gap is not None:
    assert sample(learner, 13, **gap) == 1.
  for i in range(14, 27):
    assert sample(learner, i) == 1.
  assert sample(learner, 27) == pytest.approx(1. + .25 / 150.)


def test_delayed_error_and_effort():
  def run(requests, measured, initial_force=.5):
    learner = InsightGasFactorLearner(.25)
    for i, request in enumerate(requests):
      result = sample(learner, i, request=request, measured=measured, force=initial_force if i < 2 else .5)
    return result

  assert run([0., .5] + [.5] * 12, .3) == 1.  # delayed and current errors disagree
  assert run([.5] * 8 + [.2] + [.5] * 5, .1) == 1.  # request still changing
  assert run([.5] * 13 + [.45], .48) == 1.  # measured within the recent range
  assert run([.1, .3] + [.5] * 12, .1, .2) == pytest.approx(1. + .1 * .2 / 150.)
  assert run([.5] * 14, .75) == pytest.approx(1. - .25 * .5 / 150.)


def test_high_demand_cap_and_floor():
  learner = InsightGasFactorLearner(.25)
  factor = .6
  for i in range(20):
    factor = sample(learner, i, factor, 2., 1., 2.3)
  assert factor == .6
  assert sample(learner, 20, factor, 2., 2.5, 2.3) < factor
  for i in range(21, 45):
    assert sample(learner, i, .1, 2., 3., 2.3) == .1


@pytest.mark.parametrize("saved, expected", [
  (None, 1.), (True, 1.), (False, 1.), ("0.9", 1.), (float("nan"), 1.), (float("inf"), 1.),
  (.01, .1), (0., .1), (.63, .63), (4., 3.),
])
def test_saved_factor_bounds(saved, expected):
  assert validated_gas_factor(saved) == expected


@pytest.mark.parametrize("signed", [False, True])
def test_real_ramp_and_permission(tmp_path, monkeypatch, signed):
  ci = _insight(tmp_path, monkeypatch, signed)
  # The pre-offset demand is about 850. The first 14 sends are ramp limited.
  for _ in range(14 + 13):
    _acc_tick(ci, 1., .1)
    assert ci.CC.gasfactor == 1.
  assert _acc_tick(ci, 1., .1) > 0 and ci.CC.gasfactor > 1.
  before = ci.CC.gasfactor
  for _ in range(25):
    _acc_tick(ci, 2., 2.5)
  assert ci.CC.gasfactor == before  # clipped
  if signed:
    ci.CC.insight_gas_offset_panda_authority = False
    for _ in range(25):
      assert _acc_tick(ci, 1., .1) == -30000
    assert ci.CC.gasfactor == before


@pytest.mark.parametrize("invalid", [dict(gasPressed=True), dict(brakePressed=True), dict(standstill=True),
                                    dict(parkingBrake=True), dict(stockAeb=True), dict(brakeHoldActive=True),
                                    dict(canValid=False), dict(pitch=None), dict(pitch=float('nan')),
                                    dict(vEgo=0.), dict(enabled=False), dict(active=False)])
def test_reject_invalid_samples(tmp_path, monkeypatch, invalid):
  ci = _insight(tmp_path, monkeypatch, True)
  for _ in range(35):
    _acc_tick(ci, 1., .1, **invalid)
  assert ci.CC.gasfactor == 1.


def test_override_between_acc_sends(handoff):  # noqa: F811
  controller, cc, cs, step = handoff
  cs.vEgo, cs.aEgo, cc.actuators.accel = 12., 0., .5
  controller.bosch_last_gas = 600.
  for _ in range(25):
    step()
  cs.gasPressed = True
  assert step() is None
  cs.gasPressed = False
  controller.bosch_last_gas = 600.  # isolate the delay from the separate launch ramp
  for _ in range(26):
    step()
    assert controller.gasfactor == 1.
  assert step() > 0 and controller.gasfactor > 1.


@pytest.mark.parametrize("signed, expected", [(True, .1), (False, 3.)])
def test_profile_bounds_on_first_command(tmp_path, monkeypatch, signed, expected):
  from openpilot.common.params import Params
  from opendbc.car.honda.carcontroller import INSIGHT_GAS_LEARNERS

  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path / "params"))
  params = Params()
  params.put("HondaGasFactorParams", 4., block=True)
  params.put(INSIGHT_GAS_LEARNERS, {"HondaGasFactorParams": .01}, block=True)
  ci = _insight(tmp_path, monkeypatch, signed)
  assert ci.CC.gasfactor == expected
  ci.CC.bosch_last_gas = 1600.
  gas = _acc_tick(ci, .5, .5)
  assert gas == int(min(1600., 800. * sum(ci.CC.insight_coast_parts) * expected) + .5) - (128 if signed else 0)
  assert ci.CC.gasfactor == expected
