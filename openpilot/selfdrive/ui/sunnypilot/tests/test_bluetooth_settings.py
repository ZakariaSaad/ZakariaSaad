"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from types import SimpleNamespace

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.sunnypilot.layouts.settings import connect_phone, device
from openpilot.selfdrive.ui.widgets import pairing_dialog
from openpilot.system.ui.widgets import DialogResult


class TestBluetoothSettings(OpenpilotTestCase):
  def test_qr_is_the_connect_phone_code(self, mocker):
    drawn = []
    for module in (connect_phone, pairing_dialog):
      mocker.patch.object(module, "make_texture", side_effect=lambda text: drawn.append(text) or SimpleNamespace(id=0), create=True)
    layout = connect_phone.ConnectPhoneLayout.__new__(connect_phone.ConnectPhoneLayout)
    layout.qr_texture, layout._qr_source = None, ""
    layout._window = {"state": "open", "qr": "SLC1:abc"}
    layout._check_qr_refresh()
    assert drawn == ["SLC1:abc"]

  def test_reset_keeps_connected_phones(self, mocker):
    removed = []
    mocker.patch.object(device, "ui_state", SimpleNamespace(params=SimpleNamespace(
      all_keys=lambda: [b"IsMetric", b"SunnylinkLocalBleGrants"], remove=removed.append)))
    mocker.patch.object(device, "ConfirmDialog", side_effect=lambda text, confirm_text, callback: callback)
    mocker.patch.object(device.gui_app, "push_widget", side_effect=lambda callback: callback(DialogResult.CONFIRM))
    reboot = mocker.patch.object(device.HARDWARE, "reboot")
    device.DeviceLayoutSP._reset_settings()
    assert removed == [b"IsMetric"]
    reboot.assert_called_once_with()

  def test_mici_prompts_once_for_current_phone_and_cancels_on_exit(self, mocker):
    from openpilot.selfdrive.ui.sunnypilot.mici.layouts import connect_phone as mici

    window = {"state": "open", "held": True, "seq": 1, "prompt": {"step": "allow", "check": "5874", "until": 45.0}}
    mocker.patch.object(mici, "UnifiedLabel")
    mocker.patch.object(mici, "read_window", return_value=window)
    request = mocker.patch.object(mici, "write_request", return_value=2)
    check = mocker.patch.object(mici, "ConnectPhoneCheckDialog")
    app = mocker.patch.object(mici, "gui_app")
    device = mocker.patch.object(mici, "device")
    mocker.patch.object(mici, "time").monotonic.side_effect = [1., 2., 3., 4.]
    dialog = mici.ConnectPhoneDialog()
    request.assert_called_once_with(mici.ui_state.params, "open")
    dialog.show_event()
    app.add_nav_stack_tick.assert_called_once_with(dialog._tick)
    dialog._tick()
    app.push_widget.assert_not_called()

    window["seq"] = 2
    dialog._tick()
    dialog._tick()
    check.assert_called_once_with("5874", mici.ui_state.params)
    app.push_widget.assert_called_once_with(check.return_value)
    dialog.hide_event()
    app.remove_nav_stack_tick.assert_called_once_with(dialog._tick)
    device.set_override_interactive_timeout.assert_called_with(None)
    request.assert_called_with(mici.ui_state.params, "cancel")
