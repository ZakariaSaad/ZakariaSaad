from unittest.mock import Mock, patch

from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import InsightShadowProcess, insight_onroad


def test_shadow_process_failure_is_optional():
  shadow = InsightShadowProcess("insight_brake_shadow", "unused", lambda *_: True)
  with patch.object(PythonProcess, "start", side_effect=OSError) as spawn:
    shadow.start()
    shadow.start()
    assert spawn.call_count == 1
    assert shadow.proc is None
    shadow.stop(block=False)
    shadow.start()
    assert spawn.call_count == 2

  shadow.proc = Mock(pid=42, exitcode=1)
  shadow.proc.is_alive.return_value = False
  state = shadow.get_process_state_msg()
  assert not state.running and not state.shouldBeRunning and state.exitCode == 1
  assert PythonProcess.get_process_state_msg(shadow).shouldBeRunning


def test_shadow_shutdown_never_joins_on_manager_tick():
  shadow = InsightShadowProcess("insight_brake_shadow", "unused", lambda *_: True)
  stuck = Mock(pid=42, exitcode=None)
  stuck.kill.side_effect = ProcessLookupError
  shadow.proc = stuck
  shadow.stop(block=False)
  shadow.stop(block=False)
  shadow.start()
  stuck.kill.assert_called()
  stuck.join.assert_not_called()
  assert shadow.proc is stuck


def test_insight_onroad_gate():
  cp = Mock(carFingerprint="HONDA_INSIGHT", openpilotLongitudinalControl=True)
  assert insight_onroad(True, Mock(), cp)
  assert not insight_onroad(False, Mock(), cp)
  cp.openpilotLongitudinalControl = False
  assert not insight_onroad(True, Mock(), cp)
  cp.carFingerprint, cp.openpilotLongitudinalControl = "OTHER", True
  assert not insight_onroad(True, Mock(), cp)
