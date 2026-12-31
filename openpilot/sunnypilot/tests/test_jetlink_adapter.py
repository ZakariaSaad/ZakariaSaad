"""Exercise the pinned Jetlink adapter, handover, and selfdrived with no USB or external host."""
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import numpy as np

from jetlink.openpilot import joining, testing
from jetlink.openpilot.interface import STATES
from jetlink.openpilot.model_state import JetlinkModelState, SLOW_FRAME
from openpilot.cereal import custom, log, messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware.usb import CHESTNUT_ROM_USB_IDS, CHESTNUT_USB_IDS
from openpilot.common.params import Params
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD, Events, EventsSP
from openpilot.sunnypilot import jetlink_adapter as adapter
from openpilot.sunnypilot.selfdrive.selfdrived.events import EVENTS_SP, ET
from openpilot.sunnypilot.sunnylink.athena.params_guard import BLOCKED_PARAMS

Names = custom.OnroadEventSP.EventName


class TestAdapter(OpenpilotTestCase):
  def test_adapter_and_runners(self):
    self.assertEqual(testing.check_adapter(adapter, heavy=('openpilot.common.params', 'openpilot.common.swaglog', 'openpilot.cereal')), [])
    for path in ('selfdrive/modeld', 'sunnypilot/modeld_v2'):
      self.assertEqual(testing.check_seam(Path(BASEDIR) / 'openpilot' / path / 'modeld.py'), [])
    self.assertEqual(adapter.owner_config().chestnut_ids, set(CHESTNUT_USB_IDS + CHESTNUT_ROM_USB_IDS))
    self.assertEqual(adapter.owner_config().adapter, adapter.__name__)
    self.assertEqual(tuple(custom.ModelDataV2SP.AcceleratorState.schema.enumerants), STATES)

  def test_local_only(self):
    keys = {'JetlinkLink', 'JetlinkChargePhone', 'JetlinkProgress', 'JetlinkSpec', 'JetlinkFetch', 'Offroad_JetlinkUnavailable'}
    self.assertLessEqual(keys, BLOCKED_PARAMS)
    self.assertLessEqual(keys, {k.decode() if isinstance(k, bytes) else k for k in Params().all_keys()})
    self.assertFalse(adapter.hooks().prepare(False))
    self.assertFalse(adapter.should_run(False, None, None))
    for mode in (0, 1, 2, 3, 4, -1):
      Params().put('JetlinkLink', mode)
      self.assertEqual((adapter.link_on(), adapter.link_holds_port()), (mode in (1, 2, 3), mode in (1, 2)))
      self.assertFalse(adapter.hooks().prepare(True))  # a local Chestnut wins
    (adapter.adapter().params_dir() / 'JetlinkLink').write_bytes(b'bad')
    self.assertFalse(adapter.link_on())

  def test_unavailable(self):
    for failure in (patch.dict(sys.modules, {'jetlink.openpilot.hooks': None}), patch.object(adapter, 'API', -1)):
      with failure:
        hooks = adapter.hooks.__wrapped__()
      self.assertEqual(testing.check_fallback(hooks, link_on=adapter.link_on), [])
      Params().put('JetlinkLink', 1)
      self.assertTrue(hooks.reason())
      self.assertFalse(hooks.prepare(False))
      model = object()
      self.assertIs(hooks.attach(model, model, 1, 1), model)
      self.assertFalse(hooks.should_run(True, None, None))
      self.assertTrue(hooks.shutdown_step(True))
      Params().remove('JetlinkLink')

  def test_action_and_blendful(self):
    action_from = adapter.adapter().action_function()
    out = {'action': np.array([[0.4, 0.5]], dtype=np.float32)}
    prev = log.ModelDataV2.Action()
    kwargs = {'turn_signal_active': False, 'atm_angle_mode': True, 'insight': True}
    plain = action_from(out, prev, .3, .4, 20., None, **kwargs)
    nudged = action_from(out, prev, .3, .4, 20., lambda k: .001, **kwargs)
    self.assertGreater(nudged.desiredCurvature, plain.desiredCurvature)
    self.assertGreater(plain.desiredCurvature, 0.)
    self.assertEqual(plain.desiredAcceleration, nudged.desiredAcceleration)

  def test_swap_waits_for_controls_and_mads(self):
    op = adapter.adapter()
    sm = {name: getattr(messaging.new_message(name), name) for name in op.IN_CONTROL_SERVICES}
    for enabled, mads in ((True, False), (False, True), (False, False)):
      sm['carControl'].enabled = enabled
      sm['carControlSP'].mads.enabled = mads
      self.assertEqual(op.engaged(sm), enabled or mads)
    op._sm = Mock()
    op._sm.all_alive.return_value = False
    self.assertTrue(op.in_control())
    op._sm.all_alive.return_value = True
    op._sm.all_valid.return_value = False
    self.assertTrue(op.in_control())


class Messages(dict):
  def __init__(self):
    super().__init__({k: getattr(messaging.new_message(k), k) for k in ('modelV2', 'modelDataV2SP')})
    self.alive = dict.fromkeys(self, True)
    self.valid = self.alive.copy()


class TestSwapAlerts(OpenpilotTestCase):
  def setUp(self):
    self.sm = Messages()
    self.sd = SimpleNamespace(sm=self.sm, jetlink_swaps=adapter.hooks().swap_events(DT_CTRL), enabled=False,
                              mads=SimpleNamespace(enabled=False), events=Events(), events_sp=EventsSP())

  def tick(self, state, big=False):
    self.sd.events.clear()
    self.sd.events_sp.clear()
    self.sm['modelV2'].big = big
    self.sm['modelDataV2SP'].acceleratorState = state
    SelfdriveD.update_jetlink_events(cast(SelfdriveD, self.sd))
    return self.sd.events_sp.events

  def test_switch_inhibit_then_takeover(self):
    self.sd.mads.enabled = True
    self.sm.valid['modelDataV2SP'] = False
    self.assertEqual(self.tick('ready'), [])
    self.sm.valid['modelDataV2SP'] = True
    assert Names.bigModelAvailable in self.tick('ready')
    self.sd.mads.enabled = False
    for _ in range(round(1 / DT_CTRL)):
      self.assertEqual(self.tick('running', True), [])
      assert log.OnroadEvent.EventName.bigModelLoading in self.sd.events.events
    assert Names.bigModelReady in self.tick('running', True)
    self.assertEqual(self.sd.events.events, [])
    self.sd.mads.enabled = True
    for _ in range(round(5 / DT_CTRL)):
      assert Names.bigModelLinkLost in self.tick('retrying')
    self.assertNotIn(Names.bigModelLinkLost, self.tick('retrying'))
    alert = EVENTS_SP[Names.bigModelLinkLost][ET.PERMANENT]
    assert not callable(alert)
    self.assertEqual(alert.alert_text_1, 'TAKE CONTROL')

  def test_chestnut_and_disabled(self):
    self.sd.enabled = True
    self.assertEqual(self.tick('none', True), [])
    self.assertEqual(self.tick('none'), [])
    self.sd.jetlink_swaps = None
    self.assertEqual(self.tick('ready'), [])


class TestCurrentFrame(OpenpilotTestCase):
  def test_link_failures(self):
    for failure in ('timeout', 'busy', 'nan', 'protocol', 'disconnect', 'latency', 'zero_variance', 'short'):
      with self.subTest(failure=failure):
        self.exercise(failure)

  def exercise(self, failure):
    # Real Jetlink frame path and parser, with deterministic host replies and no background USB or status threads.
    sizes = {'sim_pose': 12, 'pose': 12, 'wide_from_device_euler': 6, 'road_transform': 12, 'lane_lines': 528, 'road_edges': 264,
             'lane_lines_prob': 8, 'desire_pred': 32, 'meta': 55, 'lead_prob': 3, 'lead': 144, 'plan': 990, 'desire_state': 8, 'action': 2}
    slices, offset = {}, 0
    for name, size in sizes.items():
      slices[name] = slice(offset, offset + size)
      offset += size
    spec = SimpleNamespace(input_shapes={}, output_slices=slices, frame_skip=1, packed_nelem=12, extra_inputs=(),
                           packed_layout={'desire': (slice(0, 8), (8,)), 'traffic_convention': (slice(8, 10), (2,)),
                                          'action_t': (slice(10, 12), (2,))})
    client = Mock(deadline=.2, last_output=None, last_state=None, last_timings=(0, 0, 0), t=SimpleNamespace())
    client.infer_begin.return_value = 1
    client.infer_end.return_value = np.zeros(offset, np.float32)
    small = Mock(lat_delay=.2, chestnut=False)
    small.run.return_value = {'local': True}
    reset = Mock()
    big = JetlinkModelState(client, spec, Mock(), face=adapter.adapter().model_face(), log=Mock(), event=Mock())
    with patch.object(joining.threading.Thread, 'start'):
      joined = joining.JoiningModelState(small, Mock(), lambda *_: big, reset_small=reset, progress=Mock(), log=Mock())
    hooks = adapter.hooks.__wrapped__()
    hooks._prepared = True
    with patch.object(hooks, '_run', return_value=joined):
      self.assertIs(hooks.attach(small, small, 1344, 760), joined)
    joined._small_frames = joining.SMALL_WARMUP_FRAMES
    joined._joined = (client, spec)
    frames = dict.fromkeys(('img', 'big_img'), np.zeros(8, np.uint8))
    inputs = {'desire': np.zeros(8), 'traffic_convention': np.zeros(2), 'action_t': np.zeros(2)}
    self.assertIs(joined.run(frames, frames, inputs), small.run.return_value)  # no engagement information yet
    joined.in_control = False
    with patch.object(adapter, 'time') as clock:
      clock.monotonic.side_effect = [0., .01]
      result = joined.run(frames, frames, inputs)
    assert 'plan' in result
    self.assertEqual(result['sim_pose'].shape, (1, 6))
    self.assertEqual(result['sim_pose_stds'].shape, (1, 6))
    self.assertTrue(joined.chestnut)
    self.assertLessEqual(client.deadline, SLOW_FRAME)
    self.assertTrue(client.infer_begin.call_args.kwargs['reset'])
    joined.in_control = True
    client.last_output = client.infer_end.return_value
    client.infer_end.return_value = np.zeros(offset, np.float32)
    if failure == 'timeout':
      client.infer_end.return_value = None
    elif failure == 'busy':
      client.infer_begin.return_value = None
    elif failure == 'nan':
      client.infer_end.return_value[-1] = np.nan
    elif failure == 'zero_variance':
      client.infer_end.return_value[slices['lane_lines']][264:] = -55.
      client.infer_end.return_value[slices['lane_lines_prob']] = 5.
    elif failure == 'short':
      client.infer_end.return_value = np.zeros(offset - 1, np.float32)
    elif failure in ('disconnect', 'protocol'):
      client.infer_end.side_effect = ConnectionError() if failure == 'disconnect' else ValueError('protocol mismatch')
    with patch.object(adapter, 'time') as clock:
      clock.monotonic.side_effect = [1., 1.051 if failure == 'latency' else 1.01]
      self.assertIs(joined.run(frames, frames, inputs), small.run.return_value)
    reset.assert_called_once_with()
    self.assertFalse(joined.chestnut)
    self.assertEqual(joined.big_model_state, 'retrying')
    self.assertEqual(joined.handovers, 2)
    small.run.assert_called_with(frames, frames, inputs, None)
