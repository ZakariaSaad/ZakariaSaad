"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.widgets import DialogResult
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp
from openpilot.sunnypilot.selfdrive.car.honda_longitudinal import (
  MVL_DESCRIPTION, live_gas_available, save_live_gas_choice, save_stock_choice,
)
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.live_gas_reset import large_reset_button

DESCRIPTIONS = {
  'enforce_stock_longitudinal': tr_noop(
    'Use factory Honda ACC on the next drive. Change while parked.'
  ),
}


class HondaSettings(BrandSettings):
  def __init__(self):
    super().__init__()

    self.enforce_stock_longitudinal = toggle_item_sp(
      lambda: tr("Insight: Enforce Factory Longitudinal Control"),
      description=lambda: tr(DESCRIPTIONS["enforce_stock_longitudinal"]),
      initial_state=ui_state.params.get_bool("HondaEnforceStockLongitudinal"),
      callback=self._on_enable_enforce_stock_longitudinal,
      enabled=lambda: ui_state.is_offroad() and live_gas_available(ui_state.CP, ui_state.CP_SP, ui_state.params),
    )

    self.live_learning_gas = toggle_item_sp(
      lambda: tr("Live Learning Gas - Full MVL Longitudinal"),
      description=lambda: tr(MVL_DESCRIPTION),
      initial_state=ui_state.params.get_bool("HondaLiveLearningGas"),
      callback=self._set_live_gas,
    )
    self.items = [self.enforce_stock_longitudinal, self.live_learning_gas, large_reset_button()]
    self.update_settings()

  def _set_live_gas(self, value):
    save_live_gas_choice(ui_state, value)
    self.update_settings()

  def _on_enable_enforce_stock_longitudinal(self, state: bool):
    if state:
      def confirm_callback(result: int):
        if result == DialogResult.CONFIRM:
          save_stock_choice(ui_state, True)
        self.update_settings()

      content = (f"<h1>{self.enforce_stock_longitudinal.title}</h1><br>" +
                 f"<p>{self.enforce_stock_longitudinal.description}</p>")

      dlg = ConfirmDialog(content, tr("Enable"), rich=True)
      gui_app.set_modal_overlay(dlg, callback=confirm_callback)

    else:
      save_stock_choice(ui_state, False)
      self.update_settings()

  def update_settings(self):
    for item in self.items:
      item.set_visible(live_gas_available(ui_state.CP, ui_state.CP_SP, ui_state.params))
    self.enforce_stock_longitudinal.action_item.set_state(ui_state.params.get_bool("HondaEnforceStockLongitudinal"))
    self.live_learning_gas.action_item.set_enabled(
      ui_state.is_offroad() and live_gas_available(ui_state.CP, ui_state.CP_SP, ui_state.params))
    self.live_learning_gas.action_item.set_state(ui_state.params.get_bool("HondaLiveLearningGas"))
