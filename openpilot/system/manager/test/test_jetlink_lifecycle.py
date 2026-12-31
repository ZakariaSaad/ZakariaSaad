import os
import signal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import Mock, call, patch

from openpilot.common.hardware.usb import CHESTNUT_ROM_USB_IDS, CHESTNUT_USB_IDS
from openpilot.sunnypilot import jetlink_adapter
from openpilot.system.hardware.hardwared import HostShutdown
from openpilot.system.manager.process import RestartingPythonProcess, ensure_running
from openpilot.system.manager.process_config import managed_processes


class TestJetlinkOwner(unittest.TestCase):
  def setUp(self):
    self.clock = self.enterContext(patch("openpilot.system.manager.process.time.monotonic", return_value=10.))
    self.spawn = self.enterContext(patch("openpilot.system.manager.process.Process", side_effect=lambda **kw: Mock(exitcode=None)))
    self.owner = RestartingPythonProcess(jetlink_adapter.OWNER, jetlink_adapter.__name__, lambda *_: True)
    self.procs = {self.owner.name: self.owner}.values()

  @property
  def child(self):
    return cast(Mock, self.owner.proc)

  def tick(self, now, enabled=True):
    self.clock.return_value = now
    ensure_running(self.procs, False, Mock(), Mock(), not_run=[] if enabled else [self.owner.name])

  def test_crash_loop_then_recovery(self):
    self.tick(10.)
    now = 10.
    for delay in (10., 20., 40., 80., 160., 300., 300.):
      self.child.exitcode = 1
      self.tick(now)
      self.tick(now + delay - 0.1)
      self.assertIsNone(self.owner.proc)
      now += delay
      self.tick(now)
      self.child.start.assert_called_once()
    # A long-running owner that crashes is replaced on the next tick.
    previous = self.child
    previous.exitcode = 1
    self.tick(now + 30.)
    self.assertIsNot(self.owner.proc, previous)
    self.assertEqual(self.owner.backoff, 0.)

  def test_spawn_failure(self):
    self.spawn.side_effect = OSError("failed to fork")
    self.tick(10.)
    self.tick(11.)
    self.assertIsNone(self.owner.proc)
    self.spawn.assert_called_once()
    self.spawn.side_effect = None
    self.tick(20.)
    self.spawn.return_value.start.assert_called_once()

  def test_disable_reenable_during_slow_gadget_close(self):
    self.tick(10.)
    previous = self.child
    with patch.object(self.owner, "signal") as send, patch("openpilot.system.manager.process.join_process") as join:
      self.tick(11., enabled=False)
      self.tick(12., enabled=False)
      self.tick(15.)
      self.spawn.assert_called_once()
      send.assert_called_once_with(signal.SIGINT)
      self.tick(16.)
      self.assertEqual(send.call_args_list, [call(signal.SIGINT), call(signal.SIGKILL)])
      join.assert_not_called()
      previous.join.assert_not_called()
      previous.exitcode = -signal.SIGKILL
      self.tick(17.)
      self.assertEqual(self.spawn.call_count, 2)

  def test_cleanup_bounded_if_stuck(self):
    self.tick(10.)
    stuck = self.child
    with patch.object(self.owner, "signal") as send, patch("openpilot.system.manager.process.join_process") as join:
      self.owner.stop(block=False)
      self.clock.return_value = 16.
      self.owner.stop()
      send.assert_called_with(signal.SIGKILL)
      stuck.join.assert_not_called()
      self.assertLessEqual(max(c.args[1] for c in join.call_args_list), 5.)


class TestJetlinkHardware(unittest.TestCase):
  def test_chestnut_priority_and_removal(self):
    from jetlink.comma import port
    from jetlink.openpilot.parts import CHESTNUT_TTL

    owner = managed_processes[jetlink_adapter.OWNER]
    assert isinstance(owner, RestartingPythonProcess)
    self.assertEqual(owner.module, jetlink_adapter.__name__)
    self.assertEqual(owner.should_run, jetlink_adapter.should_run)
    ids = CHESTNUT_USB_IDS + CHESTNUT_ROM_USB_IDS
    self.assertEqual(jetlink_adapter.owner_config().chestnut_ids, frozenset(ids))

    root = Path(self.enterContext(TemporaryDirectory()))
    self.enterContext(patch.dict(os.environ, PARAMS_ROOT=str(root), OPENPILOT_PREFIX="test"))
    settings = root / "test"
    settings.mkdir()
    device = root / "usb" / "1-1"
    device.mkdir(parents=True)
    self.enterContext(patch.object(port, "USB_DEVICES", device.parent))
    clock = self.enterContext(patch("jetlink.openpilot.parts.time.monotonic", return_value=10.))
    jetlink_adapter.hooks.cache_clear()
    self.addCleanup(jetlink_adapter.hooks.cache_clear)
    for vid, pid in (*ids, (0x1209, 1)):
      (device / "idVendor").write_text(f"{vid:04x}")
      (device / "idProduct").write_text(f"{pid:04x}")
      clock.return_value += CHESTNUT_TTL + 1
      for mode in (0, 1, 2, 3, -1, 4):
        (settings / "JetlinkLink").write_text(str(mode))
        for started in (False, True):
          with self.subTest(vid=vid, pid=pid, mode=mode, started=started):
            self.assertEqual(owner.should_run(started, Mock(), Mock()), (vid, pid) not in ids and mode in (1, 2, 3))

  def test_absent_dependency_does_not_delay_poweroff(self):
    off = jetlink_adapter._NoJetlink("missing")
    shutdown = HostShutdown()
    self.assertFalse(shutdown.step(off, False, None))
    self.assertIsNone(shutdown.since)
    self.assertTrue(shutdown.step(off, True, 1.))

  def test_shutdown_awaits_host_but_has_independent_deadline(self):
    for accepted in (False, True):
      with self.subTest(accepted=accepted), patch("openpilot.system.hardware.hardwared.time.monotonic", return_value=10.) as clock:
        hooks = Mock()
        hooks.shutdown_step.return_value = False
        shutdown = HostShutdown()
        self.assertFalse(shutdown.step(hooks, False, None))
        hooks.shutdown_step.assert_called_once_with(False, "offroad since None")
        self.assertFalse(shutdown.step(hooks, True, 5.))
        self.assertEqual(shutdown.since, 10.)
        clock.return_value = 39.9
        hooks.shutdown_step.return_value = accepted
        self.assertEqual(shutdown.step(hooks, False, 5.), accepted)
        hooks.shutdown_step.assert_called_with(True, "offroad since 5.0")
        clock.return_value = 40.
        self.assertTrue(shutdown.step(hooks, False, 5.))
