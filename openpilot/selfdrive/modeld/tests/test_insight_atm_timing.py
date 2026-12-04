"""Model-side ATM timing, without model weights or vehicle I/O."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib import honda_angle_timing
from openpilot.selfdrive.modeld import modeld as native
from openpilot.sunnypilot.modeld_v2.modeld import ModelState, NavigationModelState


@pytest.mark.parametrize("saved,expected", [(0, None), (5, .005), (225, .225), (400, .400),
                                            (3, None), (404, None), (True, None), ("225", None)])
def test_lookahead_applies_only_to_timed_action_heads(saved, expected):
  lookahead = honda_angle_timing.manual_lookahead(Mock(get=Mock(return_value=saved)))
  assert lookahead == expected
  for timed_head in (True, False):
    delay, horizon = honda_angle_timing.model_times(.3, .05, .025, lookahead, timed_head)
    if timed_head and expected is not None:
      assert (delay, horizon) == (expected, expected)
    else:
      assert (delay, horizon) == pytest.approx((.4, .475))


@pytest.mark.parametrize("path", ["native", "bigv2", "ordinary"])
def test_atm_smoothing_runs_once_after_blendful(path):
  output = {"action": np.array([[4., -.2]], dtype=np.float32)}
  state = SimpleNamespace(LAT_SMOOTH_SECONDS=0., LONG_SMOOTH_SECONDS=.3, MIN_LAT_CONTROL_SPEED=.6, generation=12)
  if path == "native":
    get_action = native.get_action_from_model
  elif path == "bigv2":
    get_action = NavigationModelState.get_action_from_model.__get__(state)
  else:
    get_action = ModelState.get_action_from_model.__get__(state)

  previous = log.ModelDataV2.Action(desiredCurvature=.03)
  args = (output, previous, .475, .575, 20.)
  correction = Mock(return_value=.001)
  adjusted = get_action(*args, blendful=correction, atm_angle_mode=True)
  ordinary = get_action(*args, blendful=correction)
  assert correction.call_count == 2
  expected = native.smooth_value(.011, previous.desiredCurvature, .1)
  assert adjusted.desiredCurvature == pytest.approx(expected)
  assert ordinary.desiredCurvature == pytest.approx(.011)
  assert adjusted.desiredAcceleration == ordinary.desiredAcceleration
