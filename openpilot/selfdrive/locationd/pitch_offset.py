import math

PITCH_OFFSET_KEY = "LivePitchOffset"
PITCH_OFFSET_LIMIT = 0.03       # rad, clamp on the learned offset (and bound on a restored value)
WINDOW_DISTANCE = 50.0          # m of travel per learning window
TIME_CONSTANT = 1800.0          # s, first-order low-pass on the per-window residual
MIN_SPEED = 3.0                 # m/s, below this the window is discarded
# update() is called once per GNSS fix, so the learner expects 1-10 Hz GPS (gpsLocation 1 Hz ... gpsLocationExternal 10 Hz).
# MAX_DT must exceed the slowest expected tick interval plus jitter, or every window resets and nothing is ever learned.
MAX_DT = 2.5                    # s, a longer gap between samples discards the window
MAX_VERTICAL_ACCURACY = 3.0     # m, GNSS vertical accuracy at or above this discards the window
MAX_GRADE = 0.15                # |grade| above this: window rejected as an outlier
MAX_RESIDUAL = 0.05             # |tan(pitch) - grade| above this: window rejected as an outlier
MIN_SAMPLES = 3
SAVE_PERIOD = 60.0              # s, minimum interval between persisted writes


def sanitize_offset(value) -> float:
  """Any missing, corrupt, non-finite or out-of-range stored value becomes 0.0."""
  try:
    v = float(value)
  except (TypeError, ValueError):
    return 0.0
  if not math.isfinite(v) or abs(v) > PITCH_OFFSET_LIMIT:
    return 0.0
  return v


def load_pitch_offset(params) -> float:
  try:
    return sanitize_offset(params.get(PITCH_OFFSET_KEY))
  except Exception:
    return 0.0


def save_pitch_offset(params, offset: float) -> None:
  try:
    params.put(PITCH_OFFSET_KEY, float(offset))
  except Exception:
    pass


class PitchOffsetLearner:
  """Learns the slow accelerometer-induced pitch bias by comparing mean tan(pitch) to the GNSS altitude-slope grade.

  Corrected pitch is `pitch - offset`: a pitch that reads low (negative bias b) gives offset ~= b, so the
  correction adds |b|. Altitude grade is only trusted over >= 50 m windows of good, fast, level-enough driving.
  """

  def __init__(self, initial_offset: float = 0.0):
    self._offset = sanitize_offset(initial_offset)
    self._reset_window()
    self.windows_used = 0

  @property
  def offset(self) -> float:
    return self._offset

  def _reset_window(self) -> None:
    self._last_t: float | None = None
    self._s = 0.0
    self._start_t = 0.0
    self._samples: list[tuple[float, float, float]] = []  # (s, altitude, pitch)

  def update(self, t: float, pitch: float, v_ego: float, gps_valid: bool, altitude: float, vertical_accuracy: float) -> float:
    finite = all(math.isfinite(x) for x in (t, pitch, v_ego, altitude, vertical_accuracy))
    if not finite or not gps_valid or vertical_accuracy >= MAX_VERTICAL_ACCURACY or v_ego < MIN_SPEED:
      self._reset_window()
      return self._offset

    if self._last_t is not None:
      dt = t - self._last_t
      if dt > MAX_DT or dt <= 0.0:
        self._reset_window()
    if self._last_t is None:
      self._start_t = t
    else:
      self._s += v_ego * (t - self._last_t)
    self._last_t = t
    self._samples.append((self._s, altitude, pitch))

    if self._s >= WINDOW_DISTANCE:
      self._close_window(t)
      self._reset_window()
    return self._offset

  def _close_window(self, t: float) -> None:
    n = len(self._samples)
    if n < MIN_SAMPLES:
      return
    s0, a0, _ = self._samples[0]
    s1, a1, _ = self._samples[-1]
    ds = s1 - s0
    if ds < WINDOW_DISTANCE:
      return
    grade = (a1 - a0) / ds
    mean_tan_pitch = sum(math.tan(p) for _, _, p in self._samples) / n
    residual = mean_tan_pitch - grade
    if abs(grade) > MAX_GRADE or abs(residual) > MAX_RESIDUAL:
      return
    duration = t - self._start_t
    alpha = min(1.0, duration / TIME_CONSTANT)
    new = self._offset + alpha * (residual - self._offset)
    self._offset = max(-PITCH_OFFSET_LIMIT, min(PITCH_OFFSET_LIMIT, new))
    self.windows_used += 1
