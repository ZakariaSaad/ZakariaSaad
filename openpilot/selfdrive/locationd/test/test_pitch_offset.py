import math
import random
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.locationd.pitch_offset import (GPS_SERVICES, PITCH_OFFSET_KEY, PITCH_OFFSET_LIMIT,
                                                        InsightPitch, PitchOffsetLearner)

G = 9.81


class FakeParams:
  def __init__(self, value=None):
    self.store = {} if value is None else {PITCH_OFFSET_KEY: value}

  def get(self, key):
    return self.store.get(key)

  def put(self, key, value):
    self.store[key] = value


def grade_profile(t, mean=0.0):
  # rolling terrain: +-4% grade with two incommensurate periods, plus an optional constant slope
  return mean + 0.04 * math.sin(2 * math.pi * t / 410.0) + 0.02 * math.sin(2 * math.pi * t / 97.0 + 1.0)


def drive(learner, hours, bias, mean_grade=0.0, hz=10.0, v=22.0, seed=1, gps_valid=True, vacc=1.5, t0=0.0):
  """Synthetic drive. Returns (corrected_pitch_errors in m/s2, final t). pitch = atan(grade) + bias + noise."""
  rng = random.Random(seed)
  t, alt, errs = t0, 100.0, []
  dt = 1.0 / hz
  for _ in range(int(hours * 3600 * hz)):
    g = grade_profile(t, mean_grade)
    alt += v * dt * g / math.sqrt(1 + g * g)
    pitch = math.atan(g) + bias + rng.gauss(0.0, 0.004)
    off = learner.update(t, pitch, v, gps_valid, alt + rng.gauss(0.0, 0.15), vacc)
    errs.append(abs(math.sin(pitch - off) * G - math.sin(math.atan(g)) * G))
    t += dt
  return errs, t


def test_learns_constant_bias_and_corrects_hill_term():
  b = -0.014
  learner = PitchOffsetLearner()
  drive(learner, 2.0, b)
  assert abs(learner.offset - b) < 0.002
  # corrected sin(pitch)*g vs sin(atan(grade))*g over a fresh hour of terrain (noise-free pitch)
  err_sum, n, t = 0.0, 0, 7200.0
  for _ in range(36000):
    g = grade_profile(t)
    err_sum += math.sin(math.atan(g) + b - learner.offset) * G - math.sin(math.atan(g)) * G
    t += 0.1
    n += 1
  assert abs(err_sum / n) < 0.02
  # sign: the bias is pitch reading LOW, offset is negative, and corrected = pitch - offset raises it
  assert learner.offset < 0


def test_zero_bias_gives_zero_offset():
  learner = PitchOffsetLearner()
  drive(learner, 2.0, 0.0)
  assert abs(learner.offset) < 0.001


def test_invalid_gps_freezes_offset():
  learner = PitchOffsetLearner(initial_offset=-0.01)
  drive(learner, 1.0, -0.025, gps_valid=False)
  assert learner.offset == -0.01
  assert learner.windows_used == 0


def test_poor_vertical_accuracy_freezes_offset():
  learner = PitchOffsetLearner(initial_offset=-0.01)
  drive(learner, 1.0, -0.025, vacc=15.0)
  assert learner.offset == -0.01


def test_clamp_holds_for_large_bias():
  # |residual| = 0.1 is rejected as an outlier window, so the offset can never leave the clamp either way
  learner = PitchOffsetLearner()
  drive(learner, 2.0, -0.1)
  assert abs(learner.offset) <= PITCH_OFFSET_LIMIT
  # a bias just inside the outlier gate but beyond the clamp saturates at the clamp
  learner = PitchOffsetLearner()
  drive(learner, 3.0, -0.045)
  assert learner.offset == pytest.approx(-PITCH_OFFSET_LIMIT, abs=1e-9)


def test_low_speed_freezes_offset():
  learner = PitchOffsetLearner(initial_offset=-0.01)
  drive(learner, 1.0, -0.025, v=2.9)
  assert learner.offset == -0.01
  assert learner.windows_used == 0


def test_sustained_real_climb_learns_nothing():
  learner = PitchOffsetLearner()
  drive(learner, 2.0, 0.0, mean_grade=0.06)
  assert abs(learner.offset) < 0.002


def test_one_hz_gps_with_jitter_converges():
  rng = random.Random(5)
  learner = PitchOffsetLearner()
  b, v, alt, t = -0.014, 22.0, 100.0, 0.0
  while t < 2 * 3600:
    g = grade_profile(t)
    pitch = math.atan(g) + b + rng.gauss(0.0, 0.004)
    learner.update(t, pitch, v, True, alt + rng.gauss(0.0, 0.15), 1.5)
    step = 1.0 + rng.uniform(-0.15, 0.15)  # nominal 1 Hz, +-0.15 s timing jitter
    alt += v * step * g / math.sqrt(1 + g * g)
    t += step
  assert learner.windows_used > 500
  assert abs(learner.offset - b) < 0.002


def test_noisy_altitude_learns_with_scaled_window():
  rng = random.Random(11)
  b, v, t, alt_true = 0.0115, 25.0, 0.0, 100.0
  learner = PitchOffsetLearner()
  while t < 3 * 3600:
    g = grade_profile(t)
    pitch = math.atan(g) + b + rng.gauss(0.0, 0.004)
    learner.update(t, pitch, v, True, alt_true + rng.gauss(0.0, 8.0), 8.0)
    alt_true += v * g / math.sqrt(1 + g * g)
    t += 1.0
  assert learner.windows_used > 50
  assert abs(learner.offset - b) < 0.003


def test_window_distance_scales_with_worst_vacc_without_reset():
  learner = PitchOffsetLearner()
  assert learner._required_distance() == 50.0
  t = 0.0
  for vacc in (1.0, 1.0, 6.0):
    learner.update(t, 0.0, 10.0, True, 100.0, vacc)
    t += 1.0
  assert learner._required_distance() == pytest.approx(200.0)  # 50 * 6 / 1.5, same window still open
  assert len(learner._samples) == 3
  learner.update(t, 0.0, 10.0, True, 100.0, 15.0 - 1e-6)
  assert learner._required_distance() == pytest.approx(500.0, abs=0.01)  # the 15 m gate coincides with the 500 m cap


def test_single_gap_resets_only_that_window():
  b = -0.014
  learner = PitchOffsetLearner()
  _, t = drive(learner, 1.0, b)
  used = learner.windows_used
  # one 3 s gap (> MAX_DT) mid-drive: only the window in progress is lost
  _, t = drive(learner, 0.01, b, t0=t + 3.0, seed=7)
  _, t = drive(learner, 1.0, b, t0=t, seed=8)
  assert learner.windows_used > used + 1000
  assert abs(learner.offset - b) < 0.002
  # and a stream where every gap is 3 s learns nothing
  stale = PitchOffsetLearner()
  for i in range(2000):
    stale.update(3.0 * i, -0.02, 20.0, True, 100.0, 1.0)
  assert stale.offset == 0.0 and stale.windows_used == 0


VIN = 'A' * 17


class Messages(dict):
  def __init__(self):
    super().__init__(carState=NS(vEgo=20., canValid=True), extrinsicsCalibration=NS(rpyCalib=[0., 0., 0.]),
                     deviceMotion=NS(orientationNED=NS(valid=True), inputsOK=True, sensorsOK=True, posenetOK=True))
    for gps in GPS_SERVICES:
      self[gps] = NS(hasFix=True, source=gps, altitude=100., verticalAccuracy=1.)
    self.updated = dict.fromkeys(self, True)
    self.alive = dict.fromkeys(self, True)
    self.valid = dict.fromkeys(self, True)
    self.tick(0)

  def tick(self, i):
    self.logMonoTime = dict.fromkeys([*self, 'selfdriveState'], (100 + i) * 1_000_000_000)
    return self

  def all_checks(self, keys):
    return all(self.alive[k] and self.valid[k] for k in keys)


def trained(params):
  observer, sm = InsightPitch(params, VIN), Messages()
  for i in range(480):
    observer.update(sm.tick(i), -0.014, True)
  assert observer.valid and abs(observer.learner.offset + 0.014) < .002
  return observer


@pytest.mark.parametrize("stored", [0.5, -0.031, float("nan"), float("inf"), "garbage", None, [1], True, 10**500])
def test_bad_offset_starts_cold(stored):
  params = FakeParams()
  trained(params).save(100)
  params.store[PITCH_OFFSET_KEY]['offset'] = stored
  observer = InsightPitch(params, VIN)
  observer.update(Messages(), -0.01, True)
  assert not observer.valid and observer.learner.offset == 0.


def test_restore_checks_identity_and_mount():
  params = FakeParams()
  assert trained(params).save(100)
  assert VIN not in str(params.store)
  sm = Messages()
  for vin in ('', '0' * 17, 'B' * 17):
    other = InsightPitch(params, vin)
    other.update(sm, 0., True)
    assert other.learner.offset == 0. and not other.valid
  restored = InsightPitch(params, VIN)
  restored.update(sm, 0., True)
  assert restored.valid and restored.learner.offset < -0.01
  sm['extrinsicsCalibration'].rpyCalib[1] = 0.006
  restored.update(sm.tick(1), 0., True)
  assert restored.valid
  sm['extrinsicsCalibration'].rpyCalib[1] = 0.012
  restored.update(sm.tick(2), 0., True)
  assert restored.learner.offset == 0. and not restored.valid
  assert restored.save(200) and params.store[PITCH_OFFSET_KEY] == {}


def test_recalibrating_invalidates_pending_restore():
  params = FakeParams()
  trained(params).save(100)
  observer, sm = InsightPitch(params, VIN), Messages()
  observer.update(sm, 0., False)
  observer.update(sm.tick(1), 0., True)
  assert not observer.valid and observer.learner.accepted == 0
  assert observer.save(200) and params.store[PITCH_OFFSET_KEY] == {}


def test_failed_write_is_retried():
  class Unavailable(FakeParams):
    attempts = 0

    def put(self, key, value):
      self.attempts += 1
      if self.attempts == 1:
        raise OSError
      super().put(key, value)

  params = Unavailable()
  observer = trained(params)
  assert not observer.save(100)
  assert not observer.save(110) and params.attempts == 1
  assert observer.save(161) and params.attempts == 2
  assert not observer.save(162, force=True)


def test_no_identifiable_car_keeps_learning_in_memory():
  params, sm = FakeParams(), Messages()
  observer = InsightPitch(params, '0' * 17)
  for i in range(300):
    observer.update(sm.tick(i), -0.01, True)
  assert observer.valid and not observer.save(301, force=True) and not params.store


@pytest.mark.parametrize('key', ['deviceMotion', 'extrinsicsCalibration', 'carState'])
def test_bad_or_stale_motion_rejected(key):
  observer, sm = InsightPitch(FakeParams(), VIN), Messages()
  for i in range(20):
    sm.tick(i)
    sm.valid[key] = i >= 10
    if i >= 10:
      sm.logMonoTime[key] -= 2_000_000_000
    observer.update(sm, -0.01, True)
  assert not observer.valid and observer.learner.windows_used == 0


def test_receiver_switch_and_gps_loss():
  observer, sm = InsightPitch(FakeParams(), VIN), Messages()
  for i in range(3):
    observer.update(sm.tick(i), -0.01, True)
  sm.alive[GPS_SERVICES[0]] = False
  sm[GPS_SERVICES[1]].altitude += 3
  observer.update(sm.tick(3), -0.01, True)
  assert observer.learner.windows_used == 0
  for i in range(4, 400):
    observer.update(sm.tick(i), -0.01, True)
  assert observer.valid
  held = observer.learner.offset
  sm[GPS_SERVICES[1]].hasFix = False
  observer.update(sm.tick(400), -0.01, True)
  assert not observer.valid and observer.learner.offset == held


def test_invalid_accuracy_or_pitch_discards_window():
  learner = PitchOffsetLearner()
  for i in range(20):
    learner.update(i, float('nan') if i % 2 else 0., 20., True, 0., 1. if i % 2 else 0.)
  assert learner.windows_used == 0


def test_invalid_fix_stays_invalid_until_fresh_replacement():
  observer, sm = trained(FakeParams()), Messages()
  sm.tick(481)
  sm.logMonoTime['gpsLocationExternal'] -= 600_000_000
  observer.update(sm, -0.014, True)
  assert not observer.valid
  sm.updated['gpsLocationExternal'] = False
  observer.update(sm, -0.014, True)
  assert not observer.valid
  sm.updated['gpsLocationExternal'] = True
  observer.update(sm.tick(482), -0.014, True)
  assert observer.valid


def test_one_long_window_cannot_establish_confidence():
  observer, sm = InsightPitch(FakeParams(), VIN), Messages()
  sm['carState'].vEgo = 4.
  sm['gpsLocationExternal'].verticalAccuracy = 14.99
  for i in range(126):
    observer.update(sm.tick(i), -0.014, True)
  assert observer.learner.windows_used == 1
  assert not observer.valid


@pytest.mark.parametrize("delta_ns", [0, -50_000_000])
def test_replayed_fix_cannot_reactivate_correction(delta_ns):
  observer, sm = trained(FakeParams()), Messages()
  observer.update(sm.tick(480), -0.014, True)
  assert observer.valid
  previous = observer.learner.offset
  sm['carState'].canValid = False
  observer.update(sm, -0.014, True)
  assert not observer.valid
  sm['carState'].canValid = True
  sm.logMonoTime['gpsLocationExternal'] += delta_ns
  observer.update(sm, -0.014, True)
  assert not observer.valid and observer.learner.offset == previous
  assert not observer.learner._samples
  observer.update(sm.tick(481), -0.014, True)
  assert observer.valid and observer.learner.offset == previous


def test_correction_stays_valid_between_fixes_then_expires():
  observer, sm = trained(FakeParams()), Messages()
  observer.update(sm.tick(480), -0.014, True)
  fix = sm.logMonoTime['gpsLocationExternal']
  sm.updated['gpsLocationExternal'] = False
  sm['gpsLocation'].hasFix = False
  for i in (481, 482):
    sm.tick(i)
    sm.logMonoTime['gpsLocationExternal'] = fix
    observer.update(sm, -0.014, True)
    assert observer.valid == (i == 481)
  sm.updated['gpsLocationExternal'] = True
  observer.update(sm.tick(483), -0.014, True)
  assert observer.valid
