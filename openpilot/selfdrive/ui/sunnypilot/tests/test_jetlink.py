"""Jetlink settings and accelerator indicators using the real HUD state and isolated Params."""
import time
from unittest.mock import Mock, patch

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.mici.widgets import button
from openpilot.selfdrive.ui.sunnypilot.mici.layouts import models
from openpilot.selfdrive.ui.sunnypilot.model_info import active_source, big_model_state, carrying_model
from openpilot.selfdrive.ui.ui_state import ChestnutState, ui_state
from openpilot.sunnypilot import jetlink_adapter


class TestJetlinkUI(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    from jetlink.openpilot.status import Status
    self.link = Status(enabled=True, mode="usb", transport="USB", present=True, port="host", ready=True, reason=None,
                       progress=None, model="host model", default_model=None)
    self.params = Params()
    self.sm = messaging.SubMaster(["deviceState", "modelV2", "modelDataV2SP", "selfdriveState", "selfdriveStateSP"])
    self.enterContext(patch.dict(vars(ui_state), sm=self.sm, params=self.params, started=False, chestnut_present=False, chestnut_alert=False,
                                 _started_frame=-1, _started_prev=False, _offroad_transition_callbacks=[], _engaged_transition_callbacks=[],
                                 jetlink=None, chestnut_state=ChestnutState.DISCONNECTED))
    self.params.put_bool("IsOffroad", True, block=True)
    self.device()

  def device(self, started=False, chestnut=False):
    msg = messaging.new_message("deviceState", valid=True)
    msg.deviceState.started = started
    msg.deviceState.chestnutPresent = chestnut
    self.sm.update_msgs(time.monotonic(), [msg])

  def frame(self, state, big):
    model = messaging.new_message("modelV2", valid=True)
    model.modelV2.big = big
    sp = messaging.new_message("modelDataV2SP", valid=True)
    sp.modelDataV2SP.acceleratorState = state
    self.sm.update_msgs(time.monotonic(), [model, sp])
    ui_state._update_chestnut_state()

  def test_off_usb_iphone_and_ssh_only_wifi(self):
    with patch.object(button.gui_app, "texture"), patch.object(button, "UnifiedLabel"), patch.object(jetlink_adapter, "hooks") as hooks:
      toggle = models.JetlinkToggle()
      assert toggle.enabled and toggle.value == "off"
      hooks.return_value.status.return_value = self.link
      self.params.put_bool("AdbEnabled", True, block=True)
      for mode, value in ((1, "USB"), (2, "iPhone"), (0, "off")):
        toggle._handle_mouse_release(Mock())
        assert toggle.value == value and self.params.get("JetlinkLink") == mode
        assert not self.params.get_bool("AdbEnabled")
      self.params.put("JetlinkLink", 3, block=True)
      toggle.refresh()
      assert toggle.value == "Wi-Fi test"
      toggle._handle_mouse_release(Mock())
      assert self.params.get("JetlinkLink") == 0
      self.params.put("JetlinkLink", 99, block=True)
      toggle.refresh()
      assert toggle.value == "off"

  def test_transition_rechecks_both_device_and_manager(self):
    with patch.object(button.gui_app, "texture"), patch.object(button, "UnifiedLabel"):
      toggle = models.JetlinkToggle()
      self.params.put_bool("AdbEnabled", True, block=True)
      for started, offroad, alive in ((True, True, True), (False, False, True), (False, True, False)):
        self.params.put_bool("IsOffroad", offroad, block=True)
        self.device(started=started)
        self.sm.alive["deviceState"] = alive
        assert not toggle.enabled
        toggle._select("USB")
        assert self.params.get_bool("AdbEnabled") and self.params.get("JetlinkLink") is None

  def test_charge_is_iphone_only_and_parked(self):
    layout = models.ModelsLayoutMici.__new__(models.ModelsLayoutMici)
    layout.charge_toggle = Mock()
    for mode, started in ((1, False), (3, False), (2, True)):
      self.params.put("JetlinkLink", mode, block=True)
      self.device(started=started)
      layout._set_charge(True)
      assert not self.params.get_bool("JetlinkChargePhone")
      layout.charge_toggle.set_checked.assert_called_with(False)
    self.device()
    layout._set_charge(True)
    assert self.params.get_bool("JetlinkChargePhone")
    layout.charge_toggle.set_checked.assert_called_with(True)

  def test_host_usb_detection_and_missing_dependency(self):
    with patch.object(jetlink_adapter, "hooks") as hooks, patch("openpilot.selfdrive.ui.ui_state.cable_connected", return_value=True):
      ui_state.update_params()
      hooks.assert_not_called()
      for link, owns in ((None, False), (self.link._replace(mode="wifi"), False), (self.link, True), (self.link._replace(mode="ios"), True)):
        self.params.put("JetlinkLink", 1, block=True)
        hooks.return_value.status.return_value = link
        ui_state.usb_unknown = True
        ui_state.update_params()
        assert ui_state.jetlink_holds_port is owns
        assert ui_state.usb_unknown is not owns
        if link is None:
          assert models._jetlink_status()[0] == "unavailable"

  def test_compiled_cable_heuristic_and_real_chestnut_priority(self):
    ui_state.jetlink = self.link
    ui_state.usb_connected = ui_state.chestnut_compiled = True
    with patch("openpilot.selfdrive.ui.ui_state.usb_host_connected", return_value=False):
      for mode, chestnut, expected in ((0, False, True), (1, False, False), (2, False, False), (3, False, True), (1, True, True)):
        self.device(started=True, chestnut=chestnut)
        self.params.put("JetlinkLink", mode, block=True)
        ui_state._started_prev, ui_state.started = False, True
        ui_state._update_status()
        assert ui_state.chestnut_present is expected
    self.frame("running", True)
    assert models._jetlink_status()[0] == "standby"
    assert carrying_model()[0] != "jetlink"

  def test_offroad_icons_and_progress(self):
    for link, expected in ((self.link, ChestnutState.READY),
                           (self.link._replace(ready=False), ChestnutState.UNCOMPILED),
                           (self.link._replace(present=False), ChestnutState.DISCONNECTED),
                           (self.link._replace(progress={"stage": "build"}), ChestnutState.LOADING),
                           (self.link._replace(progress={"stage": "failed"}), ChestnutState.FAILED),
                           (Mock(enabled=True, reason=None, icon=Mock(return_value="future")), ChestnutState.DISCONNECTED),
                           (Mock(enabled=True, reason=None, icon=Mock(side_effect=RuntimeError)), ChestnutState.DISCONNECTED)):
      ui_state.jetlink = link
      ui_state._update_chestnut_state()
      assert ui_state.chestnut_state == expected
      assert big_model_state() is None
    ui_state.jetlink = self.link._replace(fetch={"state": "downloading", "got": 1 << 20, "total": 2 << 20})
    assert models._jetlink_status() == ("downloading", "1 / 2 MB")

  def test_handover_freshness_and_local_fallback(self):
    ui_state.started = True
    ui_state.jetlink = self.link
    for state in ("joining", "retrying", "ready"):
      self.frame(state, False)
      assert ui_state.chestnut_state == ChestnutState.LOADING
      assert carrying_model()[0] == "qcom"
    assert models._jetlink_status() == ("ready", "waiting for disengagement")
    ui_state.jetlink = self.link._replace(active=True, running="running", running_checkpoint="actual model")
    self.frame("running", True)
    assert ui_state.chestnut_state == ChestnutState.ACTIVE
    assert carrying_model()[:2] == ("jetlink", "actual model")
    assert active_source() == "qcom"
    for service in ("modelV2", "modelDataV2SP"):
      for field, value in (("valid", False), ("alive", False), ("logMonoTime", 0), ("recv_frame", -1)):
        self.frame("running", True)
        getattr(self.sm, field)[service] = value
        ui_state._update_chestnut_state()
        assert ui_state.chestnut_state != ChestnutState.ACTIVE and carrying_model()[0] == "qcom"
        assert models._jetlink_status()[0] != "active"
    ui_state.jetlink = self.link._replace(fetch={"state": "active"})
    assert models._jetlink_status()[0] != "active"
    for state, big in (("running", False), ("unavailable", True), ("none", True), ("retrying", False)):
      self.frame(state, big)
      assert ui_state.chestnut_state != ChestnutState.ACTIVE
    ui_state.jetlink = self.link._replace(active=True, present=False)
    self.frame("running", True)
    assert ui_state.chestnut_state == ChestnutState.DISCONNECTED
