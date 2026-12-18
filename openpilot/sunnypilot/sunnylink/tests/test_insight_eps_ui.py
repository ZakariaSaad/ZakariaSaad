import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='requires real raylib rendering under Xvfb')


@pytest.fixture
def gui(tmp_path, monkeypatch):
  import raylib_nb as rl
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
  import raylib_nb as rl
  rl.begin_drawing()
  try:
    widget.render(rl.Rectangle(0, 0, 536, 240))
  finally:
    rl.end_drawing()


def test_honda_longitudinal_settings_show_stock_mvl_and_learner_reset(gui):
  from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.honda import HondaSettings
  from openpilot.selfdrive.ui.sunnypilot.mici.layouts.honda_longitudinal import HondaLongitudinalLayout

  app, _ = gui
  large = HondaSettings()
  assert [item.title for item in large.items] == [
    "Insight: Enforce Factory Longitudinal Control", "Live Learning Gas - Full MVL Longitudinal", "Reset Live Learning Gas",
  ]
  small = HondaLongitudinalLayout()
  assert [item.text for item in small._scroller.items] == [
    "Enforce Factory Longitudinal Control", "Live Learning Gas", "Insight experimental gas offset", "reset live gas",
  ]
  app.push_widget(small)
  draw(small)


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
                                     carFw=[{"ecu": "eps", "address": 0x18da30f1, "fwVersion": b"39990+TXM+A040\x00\x00"}])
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


def test_mici_developer_entry_requires_identified_insight_image(gui, monkeypatch):
  from opendbc.car import structs
  from opendbc.car.honda.values import CAR
  from openpilot.selfdrive.ui.ui_state import ui_state
  from openpilot.selfdrive.ui.mici.layouts.settings.developer import DeveloperLayoutMici

  app, _ = gui
  cp = structs.CarParams.new_message(brand="honda", carFingerprint=CAR.HONDA_INSIGHT,
                                     carFw=[{"ecu": "eps", "address": 0x18da30f1, "fwVersion": b"39990+TXM+A040\x00\x00"}])
  monkeypatch.setattr(ui_state, "CP", cp)
  page = DeveloperLayoutMici()
  app.push_widget(page)
  button = next(item for item in page._scroller.items if getattr(item, "text", "") == "Insight EPS controller")
  draw(page)
  assert button.is_visible
  cp.carFw[0].fwVersion = b"39990-TXM,A040\x00\x00"
  draw(page)
  assert not button.is_visible
