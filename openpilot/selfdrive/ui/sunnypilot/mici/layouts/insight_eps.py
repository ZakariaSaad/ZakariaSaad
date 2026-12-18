"""Insight EPS settings for the identified steering firmware."""
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigToggle
from openpilot.selfdrive.ui.mici.widgets.dialog import BigInputDialog
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.insight_angle import ANGLE_DESCRIPTION, ANGLE_SETTINGS, can_edit, saved_value
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps import atm_settings
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets.scroller import NavScroller


class AngleSettingButton(BigButton):
  def __init__(self, setting):
    super().__init__(setting.title, description=setting.description)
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


class InsightEpsLayout(NavScroller):
  def __init__(self):
    super().__init__()
    self._angle_mode = BigToggle("Angle Mode", initial_state=atm_settings.requested(ui_state.params),
                                 toggle_callback=self._set_angle_mode, description=ANGLE_DESCRIPTION)
    self._angle_mode.set_visible(lambda: atm_settings.insight_angle_image(ui_state.CP))
    self._angle_settings = [AngleSettingButton(setting) for setting in ANGLE_SETTINGS]
    self._scroller.add_widgets([self._angle_mode, *self._angle_settings])

  def _set_angle_mode(self, value):
    if atm_settings.insight_angle_image(ui_state.CP):
      ui_state.params.put_bool(atm_settings.ANGLE_MODE_PARAM, value, block=True)
    self._angle_mode.set_checked(atm_settings.requested(ui_state.params))

  def _refresh(self):
    self._angle_mode.set_checked(atm_settings.requested(ui_state.params))
    for button in self._angle_settings:
      button.refresh()
  def show_event(self):
    super().show_event()
    self._refresh()
