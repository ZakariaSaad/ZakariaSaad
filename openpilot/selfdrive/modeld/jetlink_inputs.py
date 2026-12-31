"""Adapt a frame for Jetlink without changing inputs needed for same-frame local fallback."""
import numpy as np

from openpilot.selfdrive.controls.lib import honda_angle_timing


def host_times(lat_delay: float, long_delay: float, frame_delay: float, action_delay: float,
               atm_angle_mode: bool, lookahead: float | None) -> np.ndarray:
  # The model can change inside run(). Prepare both possible horizons before we know which head will run.
  long_t = long_delay + frame_delay + action_delay
  if atm_angle_mode:
    _, plan_t = honda_angle_timing.model_times(lat_delay, frame_delay, action_delay, lookahead, False)
    _, action_t = honda_angle_timing.model_times(lat_delay, frame_delay, action_delay, lookahead, True)
  else:
    plan_t = action_t = lat_delay + frame_delay + action_delay
  return np.array([[plan_t, long_t], [action_t, long_t]], dtype=np.float32)


def for_host(big, bufs, transforms, inputs):
  # Legacy bundles call these input_imgs and big_input_imgs. Their adapters iterate the supplied keys,
  # so aliases cannot be added to the local frame dictionary.
  if 'img' not in bufs or 'big_img' not in bufs:
    names = {'big_img' if 'big' in name else 'img': name for name in bufs}
    bufs = {key: bufs[name] for key, name in names.items()}
    transforms = {key: transforms[name] for key, name in names.items()}
  # Jetlink pulses desire in place. The local model must see the original vector when a host frame fails.
  inputs = {name: value.copy() if name.startswith('desire') else value for name, value in inputs.items()}
  if 'jetlink_times' in inputs:
    times = inputs.pop('jetlink_times')
    inputs['action_t'] = times[int('action' in big.output_slices)]
  return bufs, transforms, inputs
