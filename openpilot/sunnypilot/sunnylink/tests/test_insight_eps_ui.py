"""Rendered owner-confirmation controls; backend admission is tested separately."""
import importlib
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='requires real raylib rendering under Xvfb')


@pytest.fixture
def gui(tmp_path, monkeypatch):
  import pyray as rl
  from openpilot.common.params import Params
  from openpilot.selfdrive.ui.ui_state import ui_state
  from openpilot.system.ui.lib.application import gui_app
  params = Params(str(tmp_path / 'params'))
  params.put_bool('IsOffroad', True, block=True)
  monkeypatch.setattr(ui_state, 'params', params)
  monkeypatch.setattr(ui_state, 'is_offroad', lambda: True)
  monkeypatch.setattr(type(ui_state), 'engaged', property(lambda self: False))
  monkeypatch.setattr(gui_app, '_nav_stack', [])
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  gui_app.init_window('Insight EPS settings tests')
  yield gui_app, params
  gui_app.close()


def draw(widget):
  import pyray as rl
  rl.begin_drawing()
  try:
    widget.render(rl.Rectangle(0, 0, 536, 240))
  finally:
    rl.end_drawing()


def test_mici_recovery_and_toggle_call_shared_guard_only_after_explicit_action(gui):
  from openpilot.sunnypilot.sunnylink import insight_eps
  from openpilot.selfdrive.ui.sunnypilot.mici.layouts.insight_eps import InsightEpsLayout, FirmwareOwnerConfirmation
  app, params = gui
  with patch.object(insight_eps, 'confirm_installed_firmware') as confirm, patch.object(insight_eps, 'apply_enabled') as enable:
    page = InsightEpsLayout()
    app.push_widget(page)
    draw(page)
    recovery = FirmwareOwnerConfirmation(page._confirm)
    app.push_widget(recovery)
    draw(recovery)
    confirm.assert_not_called()
    enable.assert_not_called()
    page._confirm()
    confirm.assert_called_once_with(params, True)
    assert params.get('HondaEpsFirmwareVerifiedSha256') is None
    page._set_enabled(True)
    enable.assert_called_once_with(params, True)


def test_mici_rejection_restores_requested_toggle_and_shows_error(gui):
  from openpilot.sunnypilot.sunnylink import insight_eps
  from openpilot.selfdrive.ui.sunnypilot.mici.layouts.insight_eps import InsightEpsLayout
  from openpilot.selfdrive.ui.mici.widgets.dialog import BigDialog
  app, params = gui
  with patch.object(insight_eps, 'apply_enabled', side_effect=ValueError('fresh off-road state required')):
    page = InsightEpsLayout()
    app.push_widget(page)
    page._set_enabled(True)
    assert not params.get_bool(insight_eps.ENABLED)
    assert isinstance(app.get_active_widget(), BigDialog)
    draw(app.get_active_widget())


def test_mici_toggles_preserve_inactive_controls_and_hide_imported_mode(gui, monkeypatch):
  from openpilot.selfdrive.ui.mici.layouts.settings.toggles import TogglesLayoutMici
  from openpilot.selfdrive.ui.ui_state import ui_state
  app, _ = gui
  monkeypatch.setattr(ui_state, 'CP', None)
  page = TogglesLayoutMici()
  app.push_widget(page)
  assert not hasattr(page, "_experimental_btn")
  assert all(key != "DynamicExperimentalControl" for key, _ in page._refresh_toggles)
  assert not page._experimental_mode.is_visible
  assert not page._experimental_mode.enabled
  page._update_toggles()
  assert page._personality_toggle._options == ['aggressive', 'standard', 'relaxed']
  assert page._initial_cruise_speed in page._scroller.items
  draw(page)


def test_tici_steering_uses_same_guarded_owner_settings(gui):
  from openpilot.sunnypilot.sunnylink import insight_eps
  from openpilot.selfdrive.ui.sunnypilot.layouts.settings.steering import SteeringLayout
  app, params = gui
  with patch.object(insight_eps, 'apply_enabled') as enable:
    page = SteeringLayout()
    app.push_widget(page)
    draw(page)
    enable.assert_not_called()
    page._on_insight_eps(True)
    enable.assert_called_once_with(params, True)


def test_tici_toggles_preserve_inactive_controls_and_hide_imported_mode(gui, monkeypatch):
  from openpilot.selfdrive.ui.layouts.settings.toggles import TogglesLayout
  from openpilot.selfdrive.ui.ui_state import ui_state
  app, _ = gui
  monkeypatch.setattr(ui_state, 'CP', None)
  page = TogglesLayout()
  app.push_widget(page)
  assert not page._toggles['ExperimentalMode'].is_visible
  assert 'DynamicExperimentalControl' not in page._toggles
  assert 'InitialCruiseSpeedKph' in page._toggles
  page._update_toggles()
  assert len(page._long_personality_setting.action_item.buttons) == 3
  draw(page)


@pytest.mark.parametrize('layout', ['onroad', 'mici.onroad'])
def test_camera_choice_keeps_existing_longitudinal_capability_rule(gui, layout):
  from opendbc.car import structs
  module = importlib.import_module(f'openpilot.selfdrive.ui.{layout}.augmented_road_view')
  view = SimpleNamespace(available_streams=[module.NARROW_ROAD_CAM, module.WIDE_CAM],
                         stream_type=module.NARROW_ROAD_CAM, switch_stream=Mock())
  # Restoring a planner selector does not import the donor's camera policy.
  # Maps/navigation and this ordinary camera selection path remain independent.
  cp = structs.CarParams.new_message(openpilotLongitudinalControl=True)
  messages = {'carParams': cp, 'carState': structs.CarState.new_message(vEgo=0.)}
  module.AugmentedRoadView._switch_stream_if_needed(view, messages)
  view.switch_stream.assert_called_once_with(module.WIDE_CAM)
  view.switch_stream.reset_mock()
  view.stream_type = module.WIDE_CAM
  cp.openpilotLongitudinalControl = False
  module.AugmentedRoadView._switch_stream_if_needed(view, messages)
  view.switch_stream.assert_called_once_with(module.NARROW_ROAD_CAM)


def test_mici_developer_renders_new_descriptions_and_guarded_eps_entry(gui):
  from openpilot.selfdrive.ui.mici.layouts.settings.developer import DeveloperLayoutMici
  from openpilot.sunnypilot.sunnylink import insight_eps
  app, _ = gui
  with patch.object(insight_eps, 'confirm_installed_firmware') as confirm:
    page = DeveloperLayoutMici()
    app.push_widget(page)
    assert any(getattr(item, 'text', '') == 'Insight EPS controller' for item in page._scroller.items)
    draw(page)
    confirm.assert_not_called()


@pytest.mark.parametrize("surface", ["mici", "large"])
def test_angle_mode_shown_on_angle_image_and_latched_until_next_start(gui, monkeypatch, surface):
  from opendbc.car import structs
  from opendbc.car.honda.values import CAR, HondaFlags
  from openpilot.selfdrive.ui.ui_state import ui_state
  from openpilot.selfdrive.ui.sunnypilot.mici.layouts.insight_eps import InsightEpsLayout
  from openpilot.selfdrive.ui.sunnypilot.layouts.settings.steering import SteeringLayout

  app, params = gui
  cp = structs.CarParams.new_message(brand="honda", carFingerprint=CAR.HONDA_INSIGHT, steerControlType="angle",
                                     flags=int(HondaFlags.MEPS_ANGLE_MODE),
                                     carFw=[{"ecu": "eps", "fwVersion": b"39990+TXM+A040\x00\x00"}])
  monkeypatch.setattr(ui_state, "CP", cp)
  monkeypatch.setattr(ui_state, "is_offroad", lambda: False)
  from pathlib import Path
  Path(params.get_param_path("HondaEpsAngleRateLimit")).write_bytes(b"not a number")
  page = InsightEpsLayout() if surface == "mici" else SteeringLayout()
  app.push_widget(page)
  draw(page)
  assert page._angle_mode.is_visible
  assert all(row.is_visible for row in page._angle_settings)
  actions = page._angle_settings if surface == "mici" else [row.action_item for row in page._angle_settings]
  assert [row.enabled for row in actions] == [True, True, False]
  page._set_angle_mode(False)
  assert params.get("HondaMepsAngleMode") is False
  assert params.get("OnroadCycleRequested") is None
  assert cp.steerControlType == "angle" and cp.flags & HondaFlags.MEPS_ANGLE_MODE

  cp.steerControlType, cp.flags = "torque", 0
  assert page._angle_mode.is_visible
  assert all(not row.is_visible for row in page._angle_settings)
  page._set_angle_mode(True)
  assert params.get("HondaMepsAngleMode") is True

  for fw in (b"39990-TXM,A040", b"39990-TXM-A040"):
    cp.carFw[0].fwVersion = fw
    assert not page._angle_mode.is_visible
  cp.carFw[0].fwVersion = b"39990+TXM+A040"
  cp.carFingerprint = CAR.HONDA_ACCORD
  assert not page._angle_mode.is_visible
