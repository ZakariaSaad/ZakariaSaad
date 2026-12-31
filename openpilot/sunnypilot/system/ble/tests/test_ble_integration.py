"""Exercise the phone protocol across the real parameter store and manager transitions."""
import json
import os

from opendbc.car.structs import car
from openpilot.common.params import ParamKeyFlag, Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.system.ble import connect_phone, grants, session
from openpilot.sunnypilot.system.ble.telemetry import TelemetryHub
from openpilot.sunnypilot.system.ble.tests.test_ble_session import Harness, full_ceremony
from openpilot.system.manager.process_config import bluetooth_ready


class TestMobileIntegration(OpenpilotTestCase):
  def test_private_state_and_startup(self):
    params = Params()
    cp = car.CarParams.new_message()
    assert params.get_default_value("BluetoothAllowed") is True
    assert params.get_default_value("BluetoothEnabled") is False
    params.put_bool("BluetoothAllowed", True, block=True)
    params.put_bool("SunnylinkEnabled", False, block=True)
    assert not bluetooth_ready(False, params, cp)

    local = {connect_phone.REQUEST_KEY, connect_phone.WINDOW_KEY, connect_phone.STATUS_KEY, grants.GRANTS_KEY, grants.KEY_KEY}
    backup = {k.decode() for k in params.all_keys(ParamKeyFlag.BACKUP)}
    assert "BluetoothAllowed" in backup and not (local | {"BluetoothEnabled"}) & backup
    for key in (connect_phone.REQUEST_KEY, connect_phone.WINDOW_KEY, connect_phone.STATUS_KEY):
      params.put(key, {"state": "open"}, block=True)
    assert bluetooth_ready(False, params, cp)
    params.clear_all(ParamKeyFlag.CLEAR_ON_MANAGER_START)
    assert not bluetooth_ready(False, params, cp)
    assert all(params.get(key) is None for key in local)

  def test_malformed_window_does_not_break_manager_or_hide_grants(self):
    params = Params()
    cp = car.CarParams.new_message()
    params.put_bool("BluetoothAllowed", True, block=True)
    params.put(connect_phone.WINDOW_KEY, [{"state": "open"}], block=True)
    assert not bluetooth_ready(True, params, cp)
    grants.save(params, [{"spki": "saved"}])
    assert bluetooth_ready(True, params, cp)

  def test_persistent_resume_and_live_trip(self, mocker):
    h = Harness(mocker)
    params = Params()
    params.put_bool("BluetoothAllowed", True, block=True)
    params.put_bool("SunnylinkEnabled", False, block=True)
    h.engine = session.Engine(params, h.window)
    h.open_window()
    phone = h.new_phone()
    assert full_ceremony(h, phone) == session.GRANT_ADDED
    comma = grants.static_private(params).public_key().public_bytes_raw()
    h.engine.on_disconnect(phone.device)

    # Recreate the daemon with a new native handle. No fresh pairing window or cloud session.
    params.clear_all(ParamKeyFlag.CLEAR_ON_MANAGER_START)
    params.clear_all(ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION)
    fresh = Params()
    cp = car.CarParams.new_message()
    assert bluetooth_ready(True, fresh, cp)
    hub = TelemetryHub()
    self.addCleanup(os.close, hub._r_fd)
    self.addCleanup(os.close, hub._w_fd)
    h.engine = session.Engine(fresh, connect_phone.ConnectPhoneWindow(), telemetry=hub)
    again = h.new_phone(device="/reconnected", lid=3)
    again.static = phone.static
    again.resume_start(comma, 1.)
    response = again.rpc("telemetry.subscribe", 1., {"topics": {"trip": {}, "driving": {"hz": 20}}})
    assert response["result"]["subscribed"] == {"trip": 1., "driving": 1.}
    hub.update_topic("trip", {"id": "test", "state": "active"}, force_push=True)
    hub.update_topic("driving", {"v_ego": 1.1})
    h.tick(2.)
    items = [json.loads(again.pop_record(session.TELEMETRY)) for _ in range(2)]
    assert {item["t"]: item["d"] for item in items} == {"trip": {"id": "test", "state": "active"}, "driving": {"v_ego": 1.1}}

    h.route(h.engine.remove(grants.load(fresh)[0]["spki"]))
    assert not again.connected and not hub.has_subscribers()
    assert not bluetooth_ready(True, params, cp)
    assert not params.get_bool("SunnylinkEnabled")
