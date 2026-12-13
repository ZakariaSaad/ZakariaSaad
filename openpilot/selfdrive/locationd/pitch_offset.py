"""Insight longitudinal pitch correction. GNSS altitude estimator adapted from ZakariaSaad/ZakariaSaad#7."""
import hashlib
import math

PITCH_OFFSET_KEY = "HondaInsightCoastPitch"
PITCH_OFFSET_LIMIT = 0.03       # rad, clamp on the learned offset (and bound on a restored value)
WINDOW_DISTANCE = 50.0          # m of travel per learning window
INITIAL_TIME_CONSTANT = 120.0  # seconds of accepted windows, independent of wall clock
TIME_CONSTANT = 1800.0          # s, first-order low-pass on the per-window residual
MIN_SPEED = 3.0                 # m/s, below this the window is discarded
# update() is called once per GNSS fix, so the learner expects 1-10 Hz GPS (gpsLocation 1 Hz ... gpsLocationExternal 10 Hz).
# MAX_DT must exceed the slowest expected tick interval plus jitter, or every window resets and nothing is ever learned.
MAX_DT = 2.5                    # s, a longer gap between samples discards the window
MAX_VERTICAL_ACCURACY = 15.0    # m, GNSS vertical accuracy at or above this discards the window
REFERENCE_VERTICAL_ACCURACY = 1.5  # m, window distance is WINDOW_DISTANCE at or below this vAcc
MAX_WINDOW_DISTANCE = 500.0     # m, cap on the vAcc-scaled window distance
MAX_GRADE = 0.15                # |grade| above this: window rejected as an outlier
MAX_RESIDUAL = 0.05             # |tan(pitch) - grade| above this: window rejected as an outlier
NOISE_GATE_SIGMAS = 2.0         # residual gate is widened by this many sigma of the altitude noise implied by vAcc and window length
MIN_SAMPLES = 3
SAVE_PERIOD = 60.0              # s, minimum interval between persisted writes


def valid_number(value, limit: float) -> bool:
  return type(value) in (int, float) and -limit <= value <= limit


class PitchOffsetLearner:
  """Learns the slow pitch bias by comparing mean tan(pitch) to the GNSS altitude-slope grade.

  Corrected pitch is `pitch - offset`: a pitch that reads low (negative bias b) gives offset ~= b, so the
  correction adds |b|. Altitude grade is only trusted over >= 50 m windows of good, fast, level-enough driving.
  """

  def __init__(self, initial_offset: float = 0.0):
    self._offset = float(initial_offset) if valid_number(initial_offset, PITCH_OFFSET_LIMIT) else 0.0
    self.accepted = 0.0
    self.reset_window()
    self.windows_used = 0

  @property
  def offset(self) -> float:
    return self._offset

  def reset_window(self) -> None:
    self._last_t: float | None = None
    self._s = 0.0
    self._vacc_max = 0.0
    self._start_t = 0.0
    self._samples: list[tuple[float, float, float]] = []  # (s, altitude, pitch)

  def update(self, t: float, pitch: float, v_ego: float, gps_valid: bool, altitude: float, vertical_accuracy: float) -> float:
    finite = all(math.isfinite(x) for x in (t, pitch, v_ego, altitude, vertical_accuracy))
    if not finite or not gps_valid or not 0.0 < vertical_accuracy < MAX_VERTICAL_ACCURACY or v_ego < MIN_SPEED:
      self.reset_window()
      return self._offset

    if self._last_t is not None:
      dt = t - self._last_t
      if dt > MAX_DT or dt <= 0.0:
        self.reset_window()
    if self._last_t is None:
      self._start_t = t
    else:
      self._s += v_ego * (t - self._last_t)
    self._last_t = t
    self._samples.append((self._s, altitude, pitch))
    # noisier altitude needs a longer baseline for the same grade noise; a worse sample grows the window, it never resets it
    self._vacc_max = max(self._vacc_max, vertical_accuracy)

    if self._s >= self._required_distance():
      self._close_window(t)
      self.reset_window()
    return self._offset

  def _required_distance(self) -> float:
    d = WINDOW_DISTANCE * max(1.0, self._vacc_max / REFERENCE_VERTICAL_ACCURACY)
    return min(max(d, WINDOW_DISTANCE), MAX_WINDOW_DISTANCE)

  def _close_window(self, t: float) -> None:
    n = len(self._samples)
    if n < MIN_SAMPLES:
      return
    s0, a0, _ = self._samples[0]
    s1, a1, _ = self._samples[-1]
    ds = s1 - s0
    if ds < self._required_distance():
      return
    grade = (a1 - a0) / ds
    mean_tan_pitch = sum(math.tan(p) for _, _, p in self._samples) / n
    residual = mean_tan_pitch - grade
    # grade noise from two altitude fixes of accuracy vacc over ds; without this allowance a fixed gate truncates the
    # noisy-altitude residual distribution and biases the learned offset toward zero
    residual_gate = MAX_RESIDUAL + NOISE_GATE_SIGMAS * math.sqrt(2.0) * self._vacc_max / ds
    if abs(grade) > MAX_GRADE or abs(residual) > residual_gate:
      return
    # Limit the confidence supplied by a single long, low-speed baseline.
    # Even the longest windows require five independent observations.
    duration = min(t - self._start_t, INITIAL_TIME_CONSTANT / 10)
    # Shorten cold start, then gradually return to the 30-minute filter.
    # A single noisy altitude window must not set the initial calibration.
    self.accepted = min(TIME_CONSTANT, self.accepted + duration)
    alpha = duration / max(INITIAL_TIME_CONSTANT, self.accepted)
    new = self._offset + alpha * (residual - self._offset)
    self._offset = max(-PITCH_OFFSET_LIMIT, min(PITCH_OFFSET_LIMIT, new))
    self.windows_used += 1


GPS_SERVICES = ['gpsLocationExternal', 'gpsLocation']
MOTION_SERVICES = ['deviceMotion', 'carState', 'extrinsicsCalibration']
CALIBRATION_CHANGE = 0.01  # rad, relative to the original mount anchor
MIN_ACCEPTED = 60.0  # seconds before publishing a usable estimate


class InsightPitch:
  """One calibration per vehicle and mount. Missing identity means an in-memory session only."""
  def __init__(self, params, vin: str):
    self.params = params
    self.vehicle = hashlib.sha256(vin.encode()).hexdigest() if len(vin) == 17 and vin != '0' * 17 else None
    self.anchor: float | None = None
    self.source: tuple[str, str] | None = None
    self._last_fix_ns: int | None = None
    self._fresh_fix = False
    self.learner = PitchOffsetLearner()
    self.valid = False
    self._last_attempt = -SAVE_PERIOD
    # Read once before entering the controls loop. Wait for calibration before using the value.
    try:
      self._stored = params.get(PITCH_OFFSET_KEY) if self.vehicle else None
    except Exception:
      self._stored = None
    self._queued = self._stored or {}

  def _calibrate(self, pitch: float) -> None:
    if self.anchor is not None and abs(pitch - self.anchor) < CALIBRATION_CHANGE:
      return
    self.anchor = pitch
    self.learner = PitchOffsetLearner()
    profile, self._stored = self._stored, None
    if (isinstance(profile, dict) and profile.get('version') == 1 and profile.get('vehicle') == self.vehicle
        and valid_number(profile.get('anchor'), math.pi) and abs(profile['anchor'] - pitch) < CALIBRATION_CHANGE
        and valid_number(profile.get('offset'), PITCH_OFFSET_LIMIT)
        and valid_number(profile.get('accepted'), TIME_CONSTANT) and profile['accepted'] >= MIN_ACCEPTED):
      self.anchor = profile['anchor']
      self.learner = PitchOffsetLearner(profile['offset'])
      self.learner.accepted = profile['accepted']

  def save(self, now: float, force: bool = False) -> bool:
    if not self.vehicle or (not force and now - self._last_attempt < SAVE_PERIOD):
      return False
    # An empty record invalidates an old mount even if the new one has no fixes yet.
    record = {}
    if self.anchor is not None and self.learner.accepted >= MIN_ACCEPTED:
      record = {"version": 1, "vehicle": self.vehicle, "anchor": self.anchor, "offset": self.learner.offset, "accepted": self.learner.accepted}
    if self._stored is not None or self._queued == record:
      return False
    self._last_attempt = now
    try:
      self.params.put(PITCH_OFFSET_KEY, record)
    except Exception:
      return False  # rate-limit retries, leave the dirty state intact
    self._queued = record
    return True

  def update(self, sm, pitch: float | None, calibrated: bool) -> None:
    self.valid = False
    cal = sm['extrinsicsCalibration']
    if sm.updated['extrinsicsCalibration'] and sm.valid['extrinsicsCalibration'] and not calibrated:
      self._stored = None
      self.anchor = None
      self.learner = PitchOffsetLearner()
    t = sm.logMonoTime
    now = t['selfdriveState']
    motion, car = sm['deviceMotion'], sm['carState']
    if not (calibrated and pitch is not None and math.isfinite(pitch) and len(cal.rpyCalib) == 3 and math.isfinite(cal.rpyCalib[1])
            and sm.all_checks(MOTION_SERVICES) and motion.orientationNED.valid and motion.inputsOK and motion.sensorsOK and motion.posenetOK
            and car.canValid and math.isfinite(car.vEgo) and abs(t['deviceMotion'] - now) <= 150_000_000 and abs(t['carState'] - now) <= 150_000_000
            and abs(t['extrinsicsCalibration'] - now) <= 1_000_000_000):
      self.learner.reset_window()
      self._fresh_fix = False
      return

    self._calibrate(float(cal.rpyCalib[1]))
    for service in GPS_SERVICES:
      gps = sm[service]
      if not (sm.alive[service] and sm.valid[service] and gps.hasFix and abs(t[service] - now) <= 1_500_000_000
              and 0.0 < gps.verticalAccuracy < MAX_VERTICAL_ACCURACY and math.isfinite(gps.altitude)):
        continue
      source = (service, str(gps.source))
      if source != self.source:
        self.learner.reset_window()
        self.source = source
        self._last_fix_ns = None
        self._fresh_fix = False
      if sm.updated[service]:
        # A repeated or out-of-order message can still be within the age
        # limit. Do not let it revive a previously valid correction.
        fix_ns = t[service]
        newer = self._last_fix_ns is None or fix_ns > self._last_fix_ns
        self._fresh_fix = newer and all(abs(fix_ns - t[key]) <= 150_000_000 for key in ('deviceMotion', 'carState', 'selfdriveState'))
        if self._fresh_fix:
          self._last_fix_ns = fix_ns
        self.learner.update(fix_ns * 1e-9, pitch, car.vEgo, self._fresh_fix, gps.altitude, gps.verticalAccuracy)
      break
    else:
      self.learner.reset_window()
      self._fresh_fix = False
      return

    self.valid = self._fresh_fix and self.learner.accepted >= MIN_ACCEPTED
