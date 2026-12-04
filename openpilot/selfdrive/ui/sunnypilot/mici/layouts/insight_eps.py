"""Insight EPS settings for the identified steering firmware."""
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigToggle, GreyBigButton
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationCircleButton, BigDialog, BigInputDialog
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.insight_angle import ANGLE_DESCRIPTION, ANGLE_SETTINGS, can_edit, saved_value
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps import atm_settings
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps.selection import FIRMWARE_BUILD
from openpilot.sunnypilot.sunnylink import insight_eps
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets.scroller import NavScroller


class AngleSettingButton(BigButton):
  def __init__(self, setting):
    super().__init__(setting.title, description=setting.description, font_size=30)
    self.setting = setting
    self.set_visible(lambda: atm_settings.tuning_available(ui_state.CP))
    self.set_enabled(lambda: can_edit(setting, ui_state))
    self.set_click_callback(self._edit)
    self.refresh()

  def refresh(self):
    self.set_value(f"{saved_value(ui_state.params, self.setting)} {self.setting.unit}")

  def _edit(self):
    setting = self.setting

    def valid(text):
      return (text.isascii() and text.isdigit() and len(text) <= 3 and int(text) <= setting.maximum and
              (not setting.parked_only or int(text) % setting.step == 0))

    def save(text):
      if can_edit(setting, ui_state) and valid(text):
        ui_state.params.put(setting.key, int(text), block=True)
      self.refresh()

    gui_app.push_widget(BigInputDialog(f"0–{setting.maximum} {setting.unit}", str(saved_value(ui_state.params, setting)),
                                       text_validator=valid, confirm_callback=save))


class FirmwareOwnerConfirmation(NavScroller):
  def __init__(self, on_confirm):
    super().__init__()
    self._scroller.add_widgets([
      GreyBigButton("owner installation statement", FIRMWARE_BUILD),
      GreyBigButton("", "Confirm only if this exact corrected build is already installed in this Insight."),
      GreyBigButton("", "The old incorrect image has the same part number. A part-number match is not firmware verification."),
      GreyBigButton("", "This records your statement. It does not read back or flash firmware, enable the controller, or engage controls."),
      BigConfirmationCircleButton("I confirm this build is installed",
                                  gui_app.texture("icons_mici/setup/driver_monitoring/dm_check.png", 64, 64),
                                  lambda: self.dismiss(on_confirm)),
    ])


class InsightEpsLayout(NavScroller):
  def __init__(self):
    super().__init__()
    self._angle_mode = BigToggle("Angle Mode", initial_state=atm_settings.requested(ui_state.params),
                                 toggle_callback=self._set_angle_mode, description=ANGLE_DESCRIPTION)
    self._angle_mode.set_visible(lambda: atm_settings.insight_angle_image(ui_state.CP))
    self._angle_settings = [AngleSettingButton(setting) for setting in ANGLE_SETTINGS]
    self._eps_toggle = BigToggle("Insight EPS controller", toggle_callback=self._set_enabled,
                              description="Use the custom Insight controller on the next drive. OFF uses the ordinary sp-steer controller.")
    self._status = BigButton("requested and effective status", "tap for details")
    self._status_details = ""
    self._status.set_click_callback(lambda: gui_app.push_widget(BigDialog("Insight EPS status", self._status_details)))
    confirm = BigButton("recover installed-firmware confirmation", FIRMWARE_BUILD,
                        description="Explicit owner installation attestation for this Insight, not an ECU firmware readback.")
    confirm.set_click_callback(lambda: gui_app.push_widget(FirmwareOwnerConfirmation(self._confirm)))
    confirm.set_enabled(lambda: ui_state.is_offroad() and not ui_state.engaged)
    self._eps_toggle.set_enabled(lambda: ui_state.is_offroad() and not ui_state.engaged)
    for torque_control in (self._eps_toggle, self._status, confirm):
      torque_control.set_visible(lambda: not atm_settings.insight_angle_image(ui_state.CP))
    self._scroller.add_widgets([self._angle_mode, *self._angle_settings, self._eps_toggle, self._status, confirm])

  def _set_angle_mode(self, value):
    if atm_settings.insight_angle_image(ui_state.CP):
      ui_state.params.put_bool(atm_settings.ANGLE_MODE_PARAM, value, block=True)
    self._angle_mode.set_checked(atm_settings.requested(ui_state.params))

  def _perform(self, operation):
    try:
      operation()
    except Exception as error:
      gui_app.push_widget(BigDialog("Insight EPS request refused", str(error)))
    self._refresh()

  def _set_enabled(self, enabled):
    self._perform(lambda: insight_eps.apply_enabled(ui_state.params, enabled))

  def _confirm(self):
    self._perform(lambda: insight_eps.confirm_installed_firmware(ui_state.params, True))

  def _refresh(self):
    state = insight_eps.status(ui_state.params)
    self._angle_mode.set_checked(atm_settings.requested(ui_state.params))
    for button in self._angle_settings:
      button.refresh()
    self._eps_toggle.set_checked(state['requested'])
    self._status_details = state['description']
    requested = 'ON' if state['requested'] else 'OFF'
    effective = 'active' if state['effective'] else 'off road / next drive' if ui_state.is_offroad() else 'ordinary controller'
    self._status.set_value(f'Requested {requested}; {effective}. Tap for details.')

  def show_event(self):
    super().show_event()
    self._refresh()
