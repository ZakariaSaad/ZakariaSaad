import math
import unittest
from unittest.mock import Mock, patch

from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import InsightShadowProcess, insight_onroad


class TestInsightShadow(unittest.TestCase):
  def setUp(self):
    self.shadow = InsightShadowProcess("insight_brake_shadow", "unused", lambda *_: True)

  def test_shadow_process_failure_is_optional(self):
    with patch.object(PythonProcess, "start", side_effect=OSError) as spawn:
      self.shadow.start()
      self.shadow.start()
      self.assertEqual(spawn.call_count, 1)
      self.assertIsNone(self.shadow.proc)
      self.shadow.stop(block=False)
      self.shadow.start()
      self.assertEqual(spawn.call_count, 2)

    crashed = Mock(pid=42, exitcode=1)
    crashed.is_alive.return_value = False
    self.shadow.proc = crashed
    state = self.shadow.get_process_state_msg()
    self.assertFalse(state.running)
    self.assertFalse(state.shouldBeRunning)
    self.assertEqual(state.exitCode, 1)
    self.assertTrue(PythonProcess.get_process_state_msg(self.shadow).shouldBeRunning)

  def test_shadow_shutdown_never_joins_on_manager_tick(self):
    stuck = Mock(pid=42, exitcode=None)
    stuck.kill.side_effect = ProcessLookupError
    self.shadow.proc = stuck
    self.shadow.stop(block=False)
    self.shadow.stop(block=False)
    self.shadow.start()
    stuck.kill.assert_called()
    stuck.join.assert_not_called()
    self.assertIs(self.shadow.proc, stuck)

  def test_stalled_worker_cannot_block_manager_cleanup(self):
    # Simulate a child still stuck in I/O after manager_cleanup's first kill.
    stuck = Mock(pid=42, exitcode=None)
    self.shadow.proc = stuck
    with patch.object(self.shadow, "signal"), patch("openpilot.system.manager.process.join_process"):
      self.shadow.stop(block=False)
      self.shadow.stop(block=True)
    stuck.kill.assert_called()
    for call in stuck.join.call_args_list:
      timeout = call.args[0] if call.args else call.kwargs.get("timeout")
      self.assertIsNotNone(timeout)
      self.assertTrue(math.isfinite(timeout))

  def test_insight_onroad_gate(self):
    cp = Mock(carFingerprint="HONDA_INSIGHT", openpilotLongitudinalControl=True)
    self.assertTrue(insight_onroad(True, Mock(), cp))
    self.assertFalse(insight_onroad(False, Mock(), cp))
    cp.openpilotLongitudinalControl = False
    self.assertFalse(insight_onroad(True, Mock(), cp))
    cp.carFingerprint, cp.openpilotLongitudinalControl = "OTHER", True
    self.assertFalse(insight_onroad(True, Mock(), cp))
