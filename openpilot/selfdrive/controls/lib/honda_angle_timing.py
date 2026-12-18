"""Model and control timing for the Honda modified-EPS angle controller."""
LAT_SMOOTH_SECONDS = 0.1


def manual_lookahead(params) -> float | None:
  # Read once at model startup. Zero ("Previous") uses the learned delay.
  try:
    value = params.get("NrdrClarityAngleLookaheadMs", return_default=True)
  except Exception:  # A missing or unreadable key uses the normal model horizon.
    return None
  return value / 1000 if type(value) is int and value in range(5, 401, 5) else None


def model_times(lateral_delay: float, frame_delay: float, action_delay: float,
                lookahead: float | None, timed_action_head: bool) -> tuple[float, float]:
  if lookahead is not None and timed_action_head:
    return lookahead, lookahead
  delay = lateral_delay + LAT_SMOOTH_SECONDS
  return delay, delay + frame_delay + action_delay
