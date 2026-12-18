"""Run the two production loops to model invocation with simulated IPC and GPU failure."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from opendbc.car.honda.tests.insight_helpers import eps, startup
from openpilot.cereal import log
from openpilot.selfdrive.modeld import modeld as stock
from openpilot.sunnypilot.modeld_v2 import modeld as selected


@pytest.mark.parametrize('runner', [stock, selected])
@pytest.mark.parametrize('atm,signal,speed,hold', [
  (True, True, .3, True), (True, True, .3001, False), (True, False, .6, True), (True, False, .6001, False),
  (False, True, 1., False), (False, False, 1., False), (False, False, 2.5, False)])
def test_insight_speed_floor_and_hold(runner, atm, signal, speed, hold):
  previous = log.ModelDataV2.Action(desiredCurvature=-.01)
  args = ({'action': np.array([[.02, .05]], np.float32)}, previous, .3, .625, speed)
  kwargs = {'turn_signal_active': signal, 'atm_angle_mode': atm, 'insight': True}

  state = SimpleNamespace(LAT_SMOOTH_SECONDS=0., LONG_SMOOTH_SECONDS=.3, MIN_LAT_CONTROL_SPEED=.3, generation=12)
  if runner is stock:
    action = runner.get_action_from_model(*args, **kwargs)
  else:
    action = runner.ModelState.get_action_from_model(state, *args, **kwargs)
  raw = .02 / max(speed, 1. if signal else 2.5)**2
  expected = previous.desiredCurvature if hold else stock.smooth_value(raw, previous.desiredCurvature, .1 if atm else 0.)
  assert action.desiredCurvature == pytest.approx(expected)


@pytest.mark.parametrize('runner', [stock, selected])
@pytest.mark.parametrize('manual,expected', [(225, .225), (0, .475)])
@pytest.mark.parametrize('startup_failure', [False, True])
def test_insight_standby_timing(monkeypatch, runner, manual, expected, startup_failure):
  cp, _ = startup([eps()], True, True)
  assert cp.longitudinalActuatorDelay == .25
  captures = []

  class Done(Exception):
    pass

  class Camera:
    width, height, buffer_len = 1344, 760, 0
    def __init__(self, *args):
      self.frame_id = 0

    @staticmethod
    def available_streams(*args, **kwargs):
      return [runner.VisionStreamType.VISION_STREAM_NARROW_ROAD]

    def connect(self, *args):
      return True

    def recv(self):
      self.frame_id += 1
      self.timestamp_sof = self.timestamp_eof = self.frame_id * 50_000_000
      assert self.frame_id <= 2
      return object()

  class Messages(dict):
    updated = {'extrinsicsCalibration': False}
    frame = 0

    def update(self, timeout):
      self.frame += 1

  messages = Messages(lateralDelay=SimpleNamespace(lateralDelay=.3), carState=SimpleNamespace(vEgo=5.),
                      driverMonitoringState=SimpleNamespace(isRHD=False), narrowRoadCameraState=SimpleNamespace(frameId=1))

  class Model:
    vision_input_names = ['img']
    constants = selected.ModelConstants
    output_slices = vision_output_slices = {'action': slice(0, 4)}
    npy = numpy_inputs = {'action_t': None}
    adapter = SimpleNamespace(input_queues={})
    desire_key = 'desire'
    LAT_SMOOTH_SECONDS, LONG_SMOOTH_SECONDS, lat_delay = 0., .3, .3

    def __init__(self, cam_w, cam_h, chestnut):
      self.chestnut = chestnut

    def warmup(self):
      if startup_failure:
        raise RuntimeError('simulated load failure')

    def run(self, frames, transforms, inputs, callback):
      captures.append((self, inputs))
      if self.chestnut:
        raise RuntimeError('simulated lost Chestnut')
      raise Done

  params = Mock()
  params.get_bool.side_effect = lambda key: key in ('LagdToggle', 'ChestnutRetry')
  params.get.side_effect = lambda key, **kwargs: manual if key == 'NrdrClarityAngleLookaheadMs' else 0
  monkeypatch.setattr(runner, 'Params', lambda: params)
  monkeypatch.setattr(runner, 'VisionIpcClient', Camera)
  monkeypatch.setattr(runner, 'ModelState', Model)
  monkeypatch.setattr(runner, 'SubMaster', lambda *_: messages)
  monkeypatch.setattr(runner, 'PubMaster', Mock())
  monkeypatch.setattr(runner, 'get_demo_car_params', lambda: cp)
  monkeypatch.setattr(runner, 'config_realtime_process', Mock())
  monkeypatch.setattr(runner, 'cloudlog', Mock())
  monkeypatch.setattr(runner, 'gc', Mock())
  monkeypatch.setattr(runner, 'chestnut_present', lambda: True)
  monkeypatch.setattr(runner, 'wait_for_chestnut', Mock())
  if runner is selected:
    monkeypatch.setattr(selected, 'get_active_bundle', Mock())
    monkeypatch.setattr(selected, '_find_driving_pkl', lambda _: 'fixture')
    monkeypatch.setattr(selected, 'setproctitle', Mock())
  else:
    monkeypatch.setattr(stock, 'chestnut_compiled', lambda: True)

  with pytest.raises(Done):
    runner.main(demo=True)
  assert [m.chestnut for m, _ in captures] == ([False] if startup_failure else [True, False])
  for model, inputs in captures:
    # 0.25 actuator, 0.30 model smoothing, 0.05 frame and 0.025 midpoint.
    np.testing.assert_array_equal(inputs['action_t'], np.array([expected, .625], dtype=np.float32))
    assert set(inputs) == {'traffic_convention', 'action_t', 'desire' if runner is selected else 'desire_pulse'}
    if runner is selected:
      assert model.parser.insight
  params.put_bool.assert_any_call("ChestnutActive", False)
