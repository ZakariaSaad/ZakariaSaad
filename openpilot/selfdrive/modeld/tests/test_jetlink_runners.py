"""Exercise real model loops, handset-independent handover and publication with simulated GPU and IPC."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from opendbc.car.honda.tests.insight_helpers import eps, startup
from opendbc.car.structs import car
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.jetlink_inputs import for_host, host_times
from openpilot.selfdrive.modeld import modeld as stock
from openpilot.sunnypilot import jetlink_adapter
from openpilot.sunnypilot.modeld_v2 import modeld as selected


def parsed_frame(accel):
  # All heads consumed by both model publishers and Blendful, through the same parser as the remote host.
  sizes = {'pose': 12, 'wide_from_device_euler': 6, 'road_transform': 12, 'lane_lines': 528, 'road_edges': 264,
           'lane_lines_prob': 8, 'desire_pred': 32, 'meta': 55, 'lead_prob': 3, 'lead': 144, 'plan': 990, 'desire_state': 8}
  outputs = {key: np.zeros((1, size), np.float32) for key, size in sizes.items()}
  outputs['action'] = np.array([[.1, accel]], np.float32)
  return jetlink_adapter.adapter().parser().parse_outputs(outputs)


class TestJetlinkRunners(OpenpilotTestCase):
  def test_stock_swap_and_same_frame_fallback(self, monkeypatch):
    self._check_runner(stock, monkeypatch)

  def test_selected_swap_and_same_frame_fallback(self, monkeypatch):
    self._check_runner(selected, monkeypatch)

  def _check_runner(self, runner, monkeypatch):
    from jetlink.openpilot.hooks import Hooks
    from jetlink.openpilot.joining import JoiningModelState, SMALL_WARMUP_FRAMES
    from jetlink.openpilot.warp import prepare_reset

    cp, _ = startup([eps()], True, True)
    local_frames, host_frames, published = [], [], []
    swap = SMALL_WARMUP_FRAMES + 1
    failed = swap + 2

    class Done(Exception):
      pass

    class Camera:
      width, height, buffer_len, frame_id = 1344, 760, 0, 0

      def __init__(self, *_):
        pass

      @staticmethod
      def available_streams(*_args, **_kwargs):
        return [runner.VisionStreamType.VISION_STREAM_NARROW_ROAD]

      def connect(self, *_):
        return True

      def recv(self):
        self.frame_id += 1
        if self.frame_id > failed + 1:
          raise Done
        self.timestamp_sof = self.timestamp_eof = self.frame_id * 50_000_000
        return self.frame_id

    class Messages(SimpleNamespace):
      frame = -1
      updated = {'extrinsicsCalibration': False}
      seen = {}

      def __getitem__(self, key):
        return getattr(self, key)

      def update(self, _timeout):
        self.frame += 1
        self['narrowRoadCameraState'].frameId = self.frame + 1

    sm = Messages(carControl=car.CarControl.new_message(latActive=True), carState=car.CarState.new_message(vEgo=10.),
                  driverMonitoringState=SimpleNamespace(isRHD=False), lateralDelay=SimpleNamespace(lateralDelay=.3),
                  narrowRoadCameraState=SimpleNamespace(frameId=0))

    class Local(runner.ModelState):
      constants = selected.ModelConstants
      lat_delay, LAT_SMOOTH_SECONDS, LONG_SMOOTH_SECONDS, MIN_LAT_CONTROL_SPEED = .3, .1, .15, .3
      generation = 11
      output_slices = {'action': slice(0, 2)}
      npy = {'action_t': None}
      # A legacy small bundle: plan only, nonstandard frame keys and no action_t input.
      vision_output_slices = {'plan': slice(0, 990)}
      _vision_input_names = ['input_imgs', 'big_input_imgs']
      _desire_key = 'desire_pulse'
      _policy_slices_list = []

      def __init__(self, cam_w, cam_h, chestnut):
        assert not chestnut
        self.chestnut = chestnut
        self.prev_desire = np.zeros(8)
        self.numpy_inputs = {'prev_feat': np.zeros(1), 'lateral_control_params': np.zeros(2)}
        self.adapter = SimpleNamespace(is_native=False, input_queues={}, numpy_inputs=self.numpy_inputs)
        if runner is stock:
          self.vision_input_names = ['img', 'big_img']

      def run(self, bufs, transforms, inputs, after_enqueue):
        frame = bufs[self.vision_input_names[0]]
        assert all(bufs[k] == frame and k in transforms for k in self.vision_input_names)
        if runner is selected:
          assert self.parser.insight
          np.testing.assert_allclose(inputs['lateral_control_params'], [10., .4])
        if frame == failed:
          assert inputs['desire_pulse'][0] == 1
          assert not self.prev_desire.any() and not self.numpy_inputs['prev_feat'].any()
        self.prev_desire[:] = 1.
        self.numpy_inputs['prev_feat'][:] = 1.
        local_frames.append(frame)
        result = parsed_frame(-.2)
        if runner is selected:
          del result['action']
        return result

    class Host:
      constants = selected.ModelConstants
      lat_delay = 0.
      LAT_SMOOTH_SECONDS, LONG_SMOOTH_SECONDS = stock.LAT_SMOOTH_SECONDS, stock.LONG_SMOOTH_SECONDS
      chestnut, behind, held = True, False, False
      vision_input_names = ['img', 'big_img']
      output_slices = {'action': slice(0, 2)}
      npy = {'action_t': None}
      get_action_from_model = staticmethod(stock.get_action_from_model)

      def run(self, bufs, transforms, inputs, after_enqueue):
        assert all(k in transforms and k in bufs for k in self.vision_input_names)
        host_frames.append((bufs['img'], inputs['action_t']))
        inputs['desire_pulse'][0] = 0
        if bufs['img'] == failed:
          if runner is stock:
            raise ConnectionError('host lost')
          self.held = True
        return parsed_frame(-.8)

    def attach(model, small, cam_w, cam_h):
      assert model is small and (cam_w, cam_h) == (Camera.width, Camera.height)
      with patch('threading.Thread.start'):
        joined = JoiningModelState(small, None, lambda *_: Host(), reset_small=prepare_reset(small),
                                   progress=Mock(), log=Mock(), in_control=lambda: sm.frame + 1 >= failed)
      joined._joined = (SimpleNamespace(deadline=1.), object())
      return jetlink_adapter._guard_frames(joined)

    hooks = Hooks(jetlink_adapter.API, jetlink_adapter.adapter, link_on=lambda: True, log=Mock())
    monkeypatch.setattr(hooks, 'prepare', lambda chestnut: not chestnut)
    monkeypatch.setattr(hooks, 'attach', attach)
    monkeypatch.setattr(jetlink_adapter, 'hooks', lambda: hooks)
    monkeypatch.setattr(jetlink_adapter, 'link_holds_port', lambda: True)
    params = Mock()
    params.get_bool.side_effect = lambda key: key in ('LagdToggle', 'Blendful')
    params.get.side_effect = lambda key, **kwargs: 225 if key == 'NrdrClarityAngleLookaheadMs' else 0
    states = []

    def publish(name, msg):
      if name == 'modelV2':
        published.append(msg.modelV2)
      elif name == 'modelDataV2SP':
        states.append(str(msg.modelDataV2SP.acceleratorState))

    pm = Mock(send=publish)
    patches = {'Params': lambda: params, 'VisionIpcClient': Camera, 'ModelState': Local, 'SubMaster': lambda *_: sm, 'PubMaster': lambda *_: pm,
               'get_demo_car_params': lambda: cp, 'config_realtime_process': Mock(), 'cloudlog': Mock(), 'gc': Mock(),
               'chestnut_present': lambda: False, 'cable_connected': lambda: True}
    for key, value in patches.items():
      monkeypatch.setattr(runner, key, value)
    if runner is selected:
      monkeypatch.setattr(selected, '_find_driving_pkl', lambda _: 'fixture')
      monkeypatch.setattr(selected, 'setproctitle', Mock())
      blendful = selected.Blendful()
      monkeypatch.setattr(blendful, 'update', Mock(wraps=blendful.update))
      monkeypatch.setattr(selected, 'Blendful', lambda: blendful)
    else:
      monkeypatch.setattr(stock, 'chestnut_compiled', lambda: True)
      monkeypatch.setattr(stock, 'usb_host_connected', lambda: False)

    with self.assertRaises(Done):
      runner.main(demo=True)

    assert local_frames == [*range(1, swap), failed, failed + 1]
    assert [f for f, _ in host_frames] == [swap, swap + 1, failed]
    for _, timing in host_frames:
      np.testing.assert_allclose(timing, [.225, .625])
    assert [(msg.frameId, msg.big) for msg in published] == [(i, swap <= i < failed) for i in range(1, failed + 2)]
    assert states == ['joining'] * (swap - 1) + ['running'] * 2 + ['retrying'] * 2
    assert published[failed - 1].action.desiredAcceleration > published[failed - 2].action.desiredAcceleration
    if runner is selected:
      assert blendful.update.call_count == len(published)
      assert all(call.kwargs['enabled'] for call in blendful.update.call_args_list)

  def test_host_metadata_and_fallback_inputs(self):
    bufs = {'input_imgs': object(), 'big_input_imgs': object()}
    transforms = {k: object() for k in (*bufs, 'light')}
    local = np.array([.47, .42], np.float32)
    inputs = {'action_t': local, 'jetlink_times': host_times(.3, .55, .05, .025, True, .225)}
    for head, lat_time in [('action', .225), ('plan', .475)]:
      host = SimpleNamespace(output_slices={head: slice(0, 2)})
      cameras, warps, prepared = for_host(host, bufs, transforms, inputs)
      assert cameras == {'img': bufs['input_imgs'], 'big_img': bufs['big_input_imgs']}
      assert warps == {'img': transforms['input_imgs'], 'big_img': transforms['big_input_imgs']}
      np.testing.assert_allclose(prepared['action_t'], [lat_time, .625])
      assert inputs['action_t'] is local
      assert 'jetlink_times' not in prepared
    np.testing.assert_allclose(host_times(.3, .55, .05, .025, False, None), [[.375, .625], [.375, .625]])

  def test_standby_recurrent_state_reset(self):
    """Use real CPU TinyJit kernels. Both sides of a native state pair can be live on failure."""
    from jetlink.openpilot.warp import prepare_reset
    from tinygrad import Tensor

    for layout in ('stock', 'native', 'legacy'):
      with self.subTest(layout=layout):
        buffers = [Tensor(np.zeros(8, np.float32), device='CPU').contiguous().realize() for _ in range(2)]
        host = np.zeros(8)
        if layout == 'legacy':
          state = SimpleNamespace(input_queues={'features': buffers[0], 'desire': buffers[1]}, numpy_inputs={'prev_feat': host}, is_native=False)
        else:
          state = SimpleNamespace(input_queues={'state': buffers[0]}, outputs={'next_state': buffers[1]},
                                  state_pairs={'state': 'next_state'}, packed_input=host, is_native=True)
        small = state if layout == 'stock' else SimpleNamespace(adapter=state)
        small.prev_desire = np.zeros(8)
        reset = jetlink_adapter.adapter().small_reset(small) or prepare_reset(small)
        for step in range(2):
          if layout != 'legacy':
            state.input_queues['state'], state.outputs['next_state'] = state.outputs['next_state'], state.input_queues['state']
          small.prev_desire.fill(1)
          host.fill(1)
          for q in buffers:
            q.assign(step + 1).realize()
          reset()
          for q in buffers:
            np.testing.assert_array_equal(q.numpy(), 0)
          assert not small.prev_desire.any() and not host.any()

  def test_blendful_precedes_atm_smoothing_once(self):
    from openpilot.cereal import log

    previous = log.ModelDataV2.Action(desiredCurvature=.03)
    inputs = ({'action': np.array([[4., -.2]], dtype=np.float32)}, previous, .225, .625, 20.)
    action_fn = jetlink_adapter.adapter().action_function()
    correction = Mock(return_value=.001)
    action = action_fn(*inputs, correction, atm_angle_mode=True, insight=True)
    correction.assert_called_once_with(.01)
    self.assertAlmostEqual(action.desiredCurvature, stock.smooth_value(.011, previous.desiredCurvature, .1))
    self.assertEqual(action.desiredAcceleration, stock.get_action_from_model(*inputs).desiredAcceleration)
