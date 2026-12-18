from types import SimpleNamespace

import pytest

from opendbc.car import car_helpers, gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from opendbc.car.structs import car

from opendbc.car.honda.tests.test_insight_atm import eps, startup
from openpilot.cereal import messaging
from openpilot.common.params import ParamKeyFlag, Params
from openpilot.selfdrive.car import card
from openpilot.sunnypilot.selfdrive.car import insight_gas_offset_drive as drive


@pytest.fixture
def params(tmp_path):
  params = Params(str(tmp_path / "params"))
  params.put_bool("OpenpilotEnabledToggle", True, block=True)
  return params


def begin(params, requested=True):
  drive.set_drive_phase(params, False)
  params.put_bool(drive.PREFERENCE, requested, block=True)
  drive.set_drive_phase(params, True)


def configure(params, supported=True, device="mici", alpha=True):
  enabled, fresh = drive.requested_configuration(params, device, lambda: supported)
  cp, _ = startup([eps()], alpha=alpha, InsightGasOffsetDriveEnabled=enabled)
  drive.seal_configuration(params, cp)
  return cp, fresh


def panda(cp, **values):
  msg = messaging.new_message("pandaStates", 1, valid=True)
  ps = msg.pandaStates[0]
  ps.pandaType = "cuatro"
  ps.safetyModel = cp.safetyConfigs[0].safetyModel
  ps.safetyParam = cp.safetyConfigs[0].safetyParam
  ps.alternativeExperience = cp.alternativeExperience
  ps.hondaInsightGasOffsetSupported = True
  ps.controlsAllowedLongitudinal = True
  for key, value in values.items():
    setattr(ps, key, value)
  return msg


def test_first_drive_latch_persists_restart_and_ignores_onroad_writes(params):
  drive.set_drive_phase(params, True)
  assert not drive.selected(configure(params)[0])
  begin(params)
  first, fresh = configure(params)
  assert drive.selected(first) and fresh
  params.put_bool(drive.PREFERENCE, False, block=True)
  seal = params.get(drive.SESSION)
  for flag in (ParamKeyFlag.CLEAR_ON_MANAGER_START, ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION, ParamKeyFlag.CLEAR_ON_OFFROAD_TRANSITION):
    params.clear_all(flag)
  drive.set_drive_phase(params, True)  # manager came back while still on-road
  assert params.get(drive.SESSION) == seal
  same, fresh = configure(params, supported=False)
  assert drive.selected(same) and not fresh
  drive.set_drive_phase(params, False)
  assert params.get(drive.SESSION) is None
  drive.set_drive_phase(params, True)
  assert not drive.selected(configure(params)[0])


@pytest.mark.parametrize("kind", ["tici", "pc", "unmatched", "disabled"])
def test_setup_unavailable_stays_baseline_this_drive(params, kind):
  begin(params)
  if kind == "disabled":
    params.put_bool("OpenpilotEnabledToggle", False, block=True)
  first, fresh = configure(params, supported=kind != "unmatched", device=kind if kind in ("tici", "pc") else "mici")
  assert not drive.selected(first) and not fresh
  params.put_bool("OpenpilotEnabledToggle", True, block=True)
  assert not any(drive.requested_configuration(params, "mici", lambda: True))


def test_new_stock_acc_after_enrolled_drive(params):
  begin(params)
  assert drive.selected(configure(params)[0])
  drive.set_drive_phase(params, False)
  drive.set_drive_phase(params, True)
  cp, fresh = configure(params, alpha=False)
  assert fresh and not drive.selected(cp) and cp.pcmCruise
  assert params.get(drive.SESSION)["effective"] is False


def test_boot_changes_require_a_new_session(params, monkeypatch):
  begin(params)
  assert drive.selected(configure(params)[0])
  monkeypatch.setattr(drive, "_boot_id", lambda: "second-boot")
  assert drive.requested_configuration(params, "mici", lambda: True) == (False, False)
  drive.set_drive_phase(params, True)
  assert params.get_bool(drive.PREFERENCE)
  assert drive.requested_configuration(params, "mici", lambda: True) == (True, True)
  monkeypatch.setattr(drive, "_boot_id", lambda: None)
  drive.set_drive_phase(params, True)
  assert drive.requested_configuration(params, "mici", lambda: True) == (False, False)
  drive.seal_configuration(params, startup([eps()], alpha=True)[0])


def test_ending_drive_during_initial_recognition_cannot_publish_old_car_params(params):
  begin(params)
  initial = params.get(drive.SESSION)["id"]
  begin(params)
  cp, _ = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  with pytest.raises(RuntimeError, match="Drive ended"):
    drive.seal_configuration(params, cp, initial)
  assert params.get(drive.SESSION)["effective"] is None


def test_cannot_seal_different_configuration_in_same_drive_or_without_start(params):
  opted, _ = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  with pytest.raises(RuntimeError, match="no active"):
    drive.seal_configuration(params, opted)
  begin(params, requested=False)
  with pytest.raises(RuntimeError, match="not requested"):
    drive.seal_configuration(params, opted)
  begin(params)
  configure(params)
  with pytest.raises(RuntimeError, match="changed during drive"):
    configure(params, alpha=False)


@pytest.mark.parametrize("case,expected", [("valid", True), ("none", False), ("multi", False), ("old", False),
                                          ("future", False), ("invalid", False), ("unmatched", False), ("wrong_hw", False)])
def test_panda_discovery_requires_current_capability(monkeypatch, case, expected):
  now = 100_000_000_000
  msg = panda(startup([eps()], alpha=True)[0])
  msg.logMonoTime = now
  if case == "none":
    msg = None
  elif case == "multi":
    msg = messaging.new_message("pandaStates", 2, valid=True, logMonoTime=now)
    for ps in msg.pandaStates:
      ps.pandaType, ps.hondaInsightGasOffsetSupported = "cuatro", True
  elif case == "old":
    msg.logMonoTime -= 1_000_000_001
  elif case == "future":
    msg.logMonoTime += 1
  elif case == "invalid":
    msg.valid = False
  elif case == "unmatched":
    msg.pandaStates[0].hondaInsightGasOffsetSupported = False
  elif case == "wrong_hw":
    msg.pandaStates[0].pandaType = "tres"
  monkeypatch.setattr(drive.messaging, "sub_sock", lambda *args, **kwargs: None)
  monkeypatch.setattr(drive.messaging, "recv_one", lambda _: msg)
  monkeypatch.setattr(drive.time, "monotonic_ns", lambda: now)
  assert drive.current_panda_support() is expected


@pytest.mark.parametrize("mismatch", [{"safetyModel": "noOutput"}, {"safetyParam": 0x3002}, {"alternativeExperience": 2},
                                      {"pandaType": "tres"}, {"hondaInsightGasOffsetSupported": False}])
def test_lost_profile_stops_acc_until_independently_matched(mismatch):
  cp, _ = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  good = panda(cp).pandaStates
  assert drive.panda_readback(cp, [], False, False) == (False, False)
  assert drive.panda_readback(cp, good, True, False) == (True, True)
  # After a positive match, stale telemetry carries baseline brake but cannot shift gas.
  assert drive.panda_readback(cp, good, False, True) == (True, False)
  assert drive.panda_readback(cp, panda(cp, **mismatch).pandaStates, True, True) == (False, False)
  assert drive.panda_readback(cp, [], False, False) == (False, False)
  assert drive.panda_readback(cp, good, True, False) == (True, True)
  # A fresh explicit mismatch still revokes confirmation if messages are infrequent.
  assert drive.panda_readback(cp, panda(cp, **mismatch).pandaStates, True, True, frequency_ok=False) == (False, False)
  assert drive.panda_readback(cp, good, True, True, frequency_ok=False) == (True, False)


@pytest.mark.parametrize(("changes", "current", "expected_offset"), [
  ({"faultStatus": "none"}, True, -128), ({"faults": []}, True, -128), ({}, True, -128),
  ({"controlsAllowedLongitudinal": False}, True, 0), ({"safetyRxChecksInvalid": True}, True, 0),
  ({"heartbeatLost": True}, True, 0), ({}, False, 0), ({"safetyParam": 0x3002}, True, None),
])
def test_encoder_follows_panda_authority_with_diagnostic_fault(tmp_path, monkeypatch, changes, current, expected_offset):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)
  ci = CarInterface(cp, sp)
  values = {"faultStatus": "faultTemp", "faults": ["interruptRateCan2"], **changes}
  ps = panda(cp, **values).pandaStates
  ci.CC.insight_gas_offset_panda_ready, ci.CC.insight_gas_offset_panda_authority = drive.panda_readback(cp, ps, current, previously_matched=True)

  cc = structs.CarControl(enabled=True, longActive=True)
  cc.actuators.longControlState = "pid"
  cc.actuators.accel = 0.8
  now = 10_000_000
  cs, _ = ci.update([(now, [])])
  cs.canValid, cs.standstill, cs.vEgo = True, False, 10.0
  ci.CS.lowspeed_source = 36.0
  _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), now)
  gas_words = [int.from_bytes(data[:2], "big", signed=True) for address, data, bus in frames if (address, bus) == (0x1df, 1)]
  assert 0 <= ci.CC.gas < 128
  assert gas_words == ([] if expected_offset is None else [round(ci.CC.gas) + expected_offset])
  assert ps[0].faultStatus == values["faultStatus"]
  assert [str(fault) for fault in ps[0].faults] == values["faults"]


def test_actual_card_constructor_and_publication(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  params = Params()
  drive.set_drive_phase(params, False)
  for key in (drive.PREFERENCE, "AlphaLongitudinalEnabled", "OpenpilotEnabledToggle"):
    params.put_bool(key, True, block=True)
  params.put("CarPlatformBundle", {"platform": "HONDA_INSIGHT", "brand": "honda"}, block=True)
  old_cp, _ = startup([eps()], alpha=False)
  old_cp.carVin = "19XZE4F50NE999999"
  old_bytes = old_cp.to_bytes()
  params.put("CarParamsCache", old_bytes, block=True)
  drive.set_drive_phase(params, True)
  monkeypatch.setattr(card.HARDWARE, "get_device_type", lambda: "mici")
  monkeypatch.setattr(card, "obd_callback", lambda *_: lambda _: None)
  monkeypatch.setattr(card, "can_comm_callbacks", lambda *_: (list, lambda _: None))
  monkeypatch.setattr(messaging, "sub_sock", lambda *a, **k: None)
  monkeypatch.setattr(messaging, "PubMaster", lambda _: SimpleNamespace(sock={"sendcan": None}))
  monkeypatch.setattr(messaging, "SubMaster", lambda _: None)
  monkeypatch.setattr(messaging, "recv_one_retry", lambda _: SimpleNamespace(can=[True]))
  def current_panda(sock):
    msg = messaging.new_message("pandaStates", 1, valid=True)
    msg.pandaStates[0].pandaType, msg.pandaStates[0].hondaInsightGasOffsetSupported = "cuatro", True
    return msg
  monkeypatch.setattr(messaging, "recv_one", current_panda)
  monkeypatch.setattr(car_helpers, "can_fingerprint", lambda _: (None, gen_empty_fingerprint()))
  monkeypatch.setattr(car_helpers, "get_vin", lambda *_: (0, 1, "19XZE4F52NE000001"))
  probes = []
  def query_firmware(*_):
    probes.append(True)
    return [eps()]
  monkeypatch.setattr(car_helpers, "get_fw_versions_ordered", query_firmware)
  monkeypatch.setattr(car_helpers, "get_present_ecus", lambda *_: set())
  monkeypatch.setattr(car_helpers, "match_fw_to_car", lambda *_: (True, {CAR.HONDA_INSIGHT}))
  cp_cache = []
  def observe_get_car(*args):
    cp_cache.append(args[5])
    return car_helpers.get_car(*args)
  monkeypatch.setattr(card, "get_car", observe_get_car)
  first = card.Car()
  assert first.insight_offset_selected and first.CI.CC.insight_gas_offset
  assert not first.CI.CC.insight_gas_offset_panda_ready
  assert params.get(drive.SESSION)["effective"] is True
  with car.CarParams.from_bytes(params.get("CarParams")) as published:
    assert drive.selected(published)
    assert published.carVin == "19XZE4F52NE000001"
  assert cp_cache == [None] and len(probes) == 1
  params.put_bool(drive.PREFERENCE, False, block=True)
  params.put("CarParamsCache", old_bytes, block=True)
  resumed = card.Car()
  assert resumed.CI.CC.insight_gas_offset and not resumed.CI.CC.insight_gas_offset_panda_ready
  assert drive.selected(cp_cache[1]) and cp_cache[1].carVin == "19XZE4F52NE000001"
  assert len(probes) == 1
