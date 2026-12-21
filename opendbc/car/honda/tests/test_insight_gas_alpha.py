"""Exercise the Insight bias learner and its real ACC_CONTROL packet path."""
import pytest

from opendbc.car.honda.carcontroller import InsightGasAlphaLearner
from opendbc.car.honda.tests.test_bosch_wind_learning import _acc_tick, _insight


def feed(learner, requests, *, start=0, alpha=.2, measured=-.1, word=10, at_set_speed=False, force=.2, limited=False):
  for frame, request in enumerate(requests, start):
    alpha = learner.update(2 * frame, alpha, request, measured, force, True, limited, word, at_set_speed)
  return alpha


def test_fractional_delay_direction():
  # At send 13, the 250 ms request is half way between sends 0 and 1.
  for first, second in [(-.4, 0.), (0., -.4)]:
    assert feed(InsightGasAlphaLearner(.25), [first, second] + [0.] * 12) == .2
  assert feed(InsightGasAlphaLearner(.25), [0.] * 13) == .2
  assert feed(InsightGasAlphaLearner(.25), [0.] * 14) > .2
  assert feed(InsightGasAlphaLearner(.2), [0.] * 11) > .2


@pytest.mark.parametrize('gap', ['missing', 'skip', 'invalid'])
def test_clean_history_required_after_gap(gap):
  learner = InsightGasAlphaLearner(.25)
  feed(learner, [0.] * 13)
  if gap != 'skip':
    assert learner.update(26, .2, 0., -.1, .2, gap != 'invalid', False, None if gap == 'missing' else 10, False) == .2
  assert feed(learner, [0.] * 13, start=14) == .2
  assert feed(learner, [0.], start=27) > .2


@pytest.mark.parametrize('recent', [[-.3] + [0.] * 5, [-.05, .01] * 3])
def test_unstable_or_ambiguous_requests(recent):
  assert feed(InsightGasAlphaLearner(.25), [0.] * 8 + recent, measured=-.02) == .2


def test_limits_and_governor():
  def bias(**kw):
    return feed(InsightGasAlphaLearner(.25), [0.] * 14, **kw)
  assert bias(limited=True) == .2
  assert bias(at_set_speed=True) == .2
  assert bias(at_set_speed=True, measured=.1) < .2
  assert bias(at_set_speed=True, word=-50) > .2
  assert bias(word=-30000, force=-.05) > .2
  assert bias(force=.05) > bias(force=.25) > .2
  assert bias(alpha=.39999, measured=-3., force=.4) == .4
  assert bias(alpha=.00001, measured=3., force=0.) == 0.
  assert bias(measured=-5., force=0.) == pytest.approx(.2 + 1 / 1500)


@pytest.mark.parametrize('invalid', [
  dict(brakePressed=True), dict(gasPressed=True), dict(canValid=False),
  dict(standstill=True), dict(stockAeb=True), dict(parkingBrake=True), dict(brakeHoldActive=True),
  dict(active=False, enabled=False, brakePressed=True), dict(enabled=False), dict(pitch=None),
  dict(pitch=float('nan')), dict(vEgo=2.99),
])
def test_reject_invalid_observation(tmp_path, monkeypatch, invalid):
  ci = _insight(tmp_path, monkeypatch, signed=True)
  ci.CC.gasalpha = .2
  for _ in range(16):
    _acc_tick(ci, 0., -.3, **invalid)
  assert ci.CC.gasalpha == .2
  # Isolate the 250 ms delay from the separate override ramp.
  ci.CC.bosch_last_gas = 500.
  for _ in range(13):
    _acc_tick(ci, 0., -.3)
  assert ci.CC.gasalpha == .2
  _acc_tick(ci, 0., -.3)
  assert ci.CC.gasalpha > .2


@pytest.mark.parametrize('signed', [False, True])
def test_auto_brake_then_true_coast(tmp_path, monkeypatch, signed):
  ci = _insight(tmp_path, monkeypatch, signed)
  ci.CC.gasalpha = .2
  for _ in range(20):
    assert _acc_tick(ci, -.43, -.8) == -30000
    assert ci.CC.insight_braking
  assert ci.CC.gasalpha == .2
  # Release the brake latch and settle inside the inactive-gas coast band.
  _acc_tick(ci, 0., -.1)
  for _ in range(20):
    assert _acc_tick(ci, -.32, -.4) == -30000
    assert not ci.CC.insight_braking
  assert ci.CC.gasalpha > .2


def test_offset_authority_and_skipped_send(tmp_path, monkeypatch):
  ci = _insight(tmp_path, monkeypatch, signed=True)
  ci.CC.gasalpha = .2
  ci.CC.insight_gas_offset_panda_authority = False
  for _ in range(20):
    _acc_tick(ci, 0., -.3)
  assert ci.CC.gasalpha == .2
  ci.CC.insight_gas_offset_panda_authority = True
  for _ in range(13):
    _acc_tick(ci, 0., -.3)
  ci.CC.insight_gas_offset_panda_ready = False
  assert _acc_tick(ci, 0., -.3) is None
  ci.CC.insight_gas_offset_panda_ready = True
  # Isolate the 250 ms delay from the separate override ramp.
  ci.CC.bosch_last_gas = 500.
  for _ in range(13):
    _acc_tick(ci, 0., -.3)
  assert ci.CC.gasalpha == .2
  _acc_tick(ci, 0., -.3)
  assert ci.CC.gasalpha > .2
