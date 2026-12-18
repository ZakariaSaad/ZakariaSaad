from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def test_map_frames_must_be_valid_and_current(monkeypatch):
  from openpilot.selfdrive.ui.mici.onroad import navigation as nav
  now = 1.0
  panel = nav.NavigationPanel.__new__(nav.NavigationPanel)
  panel._client = MagicMock()
  panel._client.is_connected.return_value = True
  panel._texture = None
  panel._frame_time = 0.
  monkeypatch.setattr(nav.rl, 'get_time', lambda: now)
  monkeypatch.setattr(nav.rl, 'update_texture', MagicMock())
  assert not panel.map_ready
  panel._texture = object()
  assert not panel.map_ready
  panel._client.recv.return_value = SimpleNamespace(data=bytes(nav.SIZE ** 2))
  panel._client.timestamp_sof = 1
  panel._update_state()
  assert panel.map_ready
  panel._client.recv.return_value = None
  now += nav.STALE_SECONDS
  panel._update_state()
  assert not panel.map_ready
  panel._client.recv.return_value = SimpleNamespace(data=bytes(nav.SIZE ** 2))
  panel._client.timestamp_sof = 0
  panel._update_state()
  assert not panel.map_ready


@pytest.mark.parametrize("enabled,destination,alert,visible", [
  (False, True, None, False), (True, False, None, False), (True, True, None, True), (True, True, object(), False),
])
def test_alert_priority(monkeypatch, enabled, destination, alert, visible):
  from openpilot.selfdrive.ui.mici.onroad import augmented_road_view as view

  class LayoutReady(Exception):
    pass

  road = MagicMock()
  road.rect = view.rl.Rectangle(0, 0, 536, 240)
  road._alert_renderer.will_render.return_value = alert, True
  monkeypatch.setattr(view, "ui_state", SimpleNamespace(sm=None, started=True, navigation_enabled=enabled, nav_destination_set=destination))
  # The first scissor call follows the panel layout and precedes any GPU drawing.
  monkeypatch.setattr(view.rl, 'begin_scissor_mode', MagicMock(side_effect=LayoutReady))
  with pytest.raises(LayoutReady):
    view.AugmentedRoadView._render(road, road.rect)
  assert road._content_rect.width == 536 - (view.PANEL_WIDTH if visible else view.SIDE_PANEL_WIDTH)
