"""Exercise mobile access against the Insight fork's typed params and paired phone transport."""
import base64
import gzip
import json
from unittest.mock import patch

from opendbc.car.honda.values import CAR
from opendbc.car.structs import car
from openpilot.common.params import Params, ParamKeyFlag
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.models import selection
from openpilot.sunnypilot.models.upstream_chestnut import OPTIONAL_MODELS
from openpilot.sunnypilot.sunnylink import model_selection
from openpilot.sunnypilot.sunnylink.athena import sunnylinkd
from openpilot.sunnypilot.system.ble import rpc, session, stream
from openpilot.sunnypilot.system.ble.tests.test_ble_session import Harness, full_ceremony


class TestBleAccess(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()
    self.rpc = rpc.Rpc(self.params)

  def call(self, method, **params):
    request = json.dumps({"id": 1, "method": method, "params": params}).encode()
    response, after = self.rpc.handle("phone", request, [], None, 0.)
    assert after is None and response is not None
    return response

  def test_local_state_private_to_both_rpc_clients(self):
    keys = {k.decode() for k in self.params.all_keys() if k.startswith(b"SunnylinkLocal")}
    assert {"SunnylinkLocalBleKey", "SunnylinkLocalBleGrants", "SunnylinkLocalConnectPhoneWindow",
            "SunnylinkLocalConnectPhoneRequest", "SunnylinkLocalBluetoothStatus"} <= keys
    dont_log = ParamKeyFlag(0x20)  # DONT_LOG is only named in common/params.h
    assert all(k.encode() in self.params.all_keys(dont_log) for k in keys)
    assert not any(k.encode() in self.params.all_keys(ParamKeyFlag.BACKUP) for k in keys)
    assert not keys.intersection(sunnylinkd.getParamsAllKeys())
    assert sunnylinkd.getParams(sorted(keys)) == {"params": "[]"}
    for key in keys:
      assert self.call("params.get", keys=["IsMetric", key])["error"]["code"] == rpc.REFUSED
      assert self.call("params.set", values={key: {}})["error"]["code"] == rpc.REFUSED

  def test_reject_entire_write_before_touching_device_state(self):
    for key, value in {
      "IsOffroad": True, "IsEngaged": False, "CarParamsSP": "x", "HondaInsightGasOffset": True,
      "HondaInsightGasOffsetLearners": {}, "HondaInsightGasOffsetSession": {}, "HondaGasFactorParams": 0.8,
      "HondaWindFactorParams": 0.3, "NrdrResetLiveGas": True, "HondaEpsAngleRateLimit": 85, "HondaMepsAngleMode": False,
      "ModelManager_SelectionRequest": {}, "ModelRunnerTypeCache": 1, "GithubSshKeys": "ignored", "DoReboot": True,
      "AthenadUploadQueue": [], "BluetoothAllowed": True, "BluetoothEnabled": True, "ParamsVersion": 42,
    }.items():
      with self.subTest(key=key):
        before = self.params.get(key)
        assert self.call("params.set", values={"Blendful": True, key: value})["error"]["code"] == rpc.REFUSED
        assert self.params.get("Blendful") is None and self.params.get(key) == before

  def test_shared_settings_and_metadata(self):
    assert self.call("params.set", values={"Blendful": True})["result"] == {"ok": ["Blendful"]}
    assert base64.b64decode(sunnylinkd.getParams(["Blendful"])["Blendful"]) == b"True"
    with patch.object(sunnylinkd, "params", self.params):
      sunnylinkd.saveParams({"Blendful": base64.b64encode(b"0").decode()})
    assert self.call("params.get", keys=["Blendful"])["result"]["values"] == {"Blendful": False}
    encoded = self.call("params.metadata")["result"]["params_metadata"]
    schema = json.loads(gzip.decompress(base64.b64decode(encoded)))
    assert "honda_insight" in schema["capabilities"]
    assert "SunnylinkLocal" not in json.dumps(schema)
    assert any(item["key"] == "HondaEnforceStockLongitudinal" for item in schema["vehicle_settings"]["honda"]["items"])

  def test_stock_acc_requires_identified_parked_insight(self):
    key = "HondaEnforceStockLongitudinal"
    for fingerprint, offroad, engaged in ((CAR.HONDA_CIVIC, True, False), (CAR.HONDA_INSIGHT, False, False), (CAR.HONDA_INSIGHT, True, True)):
      cp = car.CarParams.new_message(brand="honda", carFingerprint=fingerprint, alphaLongitudinalAvailable=True)
      self.params.put("CarParamsPersistent", cp.to_bytes(), block=True)
      self.params.put_bool("IsOffroad", offroad, block=True)
      self.params.put_bool("IsEngaged", engaged, block=True)
      assert self.call("params.set", values={key: True})["error"]["code"] == rpc.REFUSED
      assert self.params.get(key) is None
    self.params.put_bool("IsEngaged", False, block=True)
    assert self.call("params.set", values={key: True})["result"] == {"ok": [key]}
    assert self.params.get_bool(key) and not self.params.get_bool("OnroadCycleRequested")

  def test_chestnut_selection_uses_guarded_queue_and_projected_catalog(self):
    cache = "ModelManager_ModelsCache_Chestnut"
    saved = {"bundles": [{"ref": "existing", "is_big": True, "minimum_selector_version": 21}]}
    self.params.put(cache, saved, block=True)
    keys = [cache, model_selection.REVISION_KEY, model_selection.STATUS_KEY]
    values = self.call("params.get", keys=keys)["result"]["values"]
    assert {model.ref for model in OPTIONAL_MODELS} <= {b["ref"] for b in values[cache]["bundles"]}
    assert self.params.get(cache) == saved
    key = "ModelManager_ActiveBundleChestnut"
    self.params.put(key, {"ref": "existing"}, block=True)
    assert self.call("params.set", values={key: {}, "Blendful": True})["error"]["code"] == rpc.REFUSED
    assert self.params.get(selection.REQUEST_KEY) is None and self.params.get("Blendful") is None
    with patch.object(selection, "require_offroad") as guard:
      assert self.call("params.set", values={key: {}})["result"] == {"ok": [key]}
      guard.assert_called_with(self.params)
      request = self.params.get(selection.REQUEST_KEY)
      assert request["source"] == "chestnut" and request["ref"] == "Default"
      assert self.params.get(key) == {"ref": "existing"}
      after = self.call("params.get", keys=keys)["result"]["values"]
      assert after[model_selection.REVISION_KEY] == request["id"] and after[model_selection.STATUS_KEY].startswith("Pending")
      stale = {"ModelManager_DownloadRef": "", model_selection.REVISION_KEY: values[model_selection.REVISION_KEY]}
      assert self.call("params.set", values=stale)["error"]["code"] == rpc.REFUSED
      assert self.params.get(selection.REQUEST_KEY) == request

  def test_paired_ssh_stream_is_loopback_only_and_closes_on_forget(self, mocker):
    h = Harness(mocker)
    h.open_window()
    phone = h.new_phone()
    assert full_ceremony(h, phone) == session.GRANT_ADDED
    sock = mocker.patch.object(stream.socket, "socket").return_value
    sock.fileno.return_value = 42
    sock.connect_ex.return_value = 0
    sid = b"\0\x01"
    assert stream.ALLOWED_PORTS == (22,)
    h.send_record(phone, session.STREAM, sid + bytes([stream.STREAM_OPEN]) + (22).to_bytes(2, "big") + (4096).to_bytes(4, "big"), 0.)
    assert phone.pop_record(session.STREAM)[:3] == sid + bytes([stream.STREAM_OPEN_OK])
    sock.connect_ex.assert_called_once_with(("127.0.0.1", 22))
    data = bytes(range(256))
    sock.send.return_value = len(data)
    h.send_record(phone, session.STREAM, sid + bytes([stream.STREAM_DATA]) + data, 0.)
    sock.send.assert_called_once_with(data)
    sock.recv.side_effect = [data, BlockingIOError]
    h.route(h.engine.on_stream_ready(42, True, False))
    assert phone.pop_record(session.STREAM) == sid + bytes([stream.STREAM_DATA]) + data
    assert phone.rpc("phones.forgetSelf", 1.)["result"] == {}
    sock.close.assert_called_once()
    assert not h.engine.stream_selector_entries() and not phone.connected
