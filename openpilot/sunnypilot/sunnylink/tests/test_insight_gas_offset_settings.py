"""Drive-independent and rendered checks for the comma 4 Insight gas offset setting."""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from opendbc.car.honda.tests.insight_helpers import eps, startup
from opendbc.car.honda.values import CAR, HondaFlags, HondaSafetyFlags
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car import insight_gas_offset as setting
from openpilot.sunnypilot.selfdrive.car import insight_gas_offset_drive as drive
from openpilot.sunnypilot.selfdrive.car.insight_gas_offset_drive import PREFERENCE, SESSION, set_drive_phase
from openpilot.sunnypilot.sunnylink.tests.test_insight_eps_ui import draw, gui as gui


def car_params(*, enrolled=False, factory=False):
  safety_param = 0 if factory else int(HondaSafetyFlags.BOSCH_LONG)
  if enrolled:
    safety_param |= HondaSafetyFlags.INSIGHT_GAS_OFFSET
  return structs.CarParams.new_message(carFingerprint=CAR.HONDA_INSIGHT, brand="honda", flags=int(HondaFlags.BOSCH),
                                       openpilotLongitudinalControl=not factory, pcmCruise=factory, fingerprintSource="fw",
                                       safetyConfigs=[{"safetyModel": "hondaBosch", "safetyParam": int(safety_param)}])


@pytest.fixture
def state(tmp_path, monkeypatch):
  monkeypatch.setattr(setting.HARDWARE, "get_device_type", lambda: "mici")
  monkeypatch.delenv("SIMULATION", raising=False)
  params = Params(str(tmp_path / "params"))
  set_drive_phase(params, False)
  sm = messaging.SubMaster(["deviceState", "pandaStates", "carParams", "carState", "selfdriveState"], frequency=20)
  return SimpleNamespace(params=params, CP=car_params(), sm=sm)


def publish(state, *, started=False, pandas=None, missing="", invalid="", stale=""):
  # Run the real SubMaster at each service's published rate. A stale stream
  # stops six seconds ahead of the last frame; the other stream stays current.
  end = time.monotonic_ns()
  start = end - 7_000_000_000
  parked_panda = [{"pandaType": "cuatro"}]
  payload = {"deviceState": {"started": started, "startedMonoTime": start if started else 0},
             "pandaStates": parked_panda if pandas is None else pandas}
  for i in range(71):
    now = start + i * 100_000_000
    events = []
    for service, period in (("deviceState", 5), ("pandaStates", 1)):
      if i % period or service == missing or (service == stale and i > 10):
        continue
      msg = messaging.new_message(service, len(payload[service]) if service == "pandaStates" else None,
                                  valid=(service != invalid), logMonoTime=now)
      setattr(msg, service, payload[service])
      events.append(msg.as_reader())
    state.sm.update_msgs(now * 1e-9, events)
  return end


@pytest.mark.parametrize("problem", ["missing", "stale", "invalid"])
def test_unconfirmed_device_state_cannot_enable(state, problem):
  state.params.put_bool("OffroadMode", True, block=True)
  publish(state, **{problem: "deviceState"})
  assert not setting.offset_offroad(state)
  assert not setting.save_offset_choice(state, True)
  assert not state.params.get_bool(PREFERENCE)


@pytest.mark.parametrize("problem", ["missing", "stale", "invalid"])
def test_confirmed_offroad_can_edit_without_usable_panda_telemetry(state, problem):
  publish(state, **{problem: "pandaStates"})
  assert setting.save_offset_choice(state, True)
  assert setting.offset_status(state) == "Requested next drive"
  assert setting.save_offset_choice(state, False)
  assert setting.offset_status(state) == "Off next drive"


def test_fresh_device_state_at_offroad_timeout_cadence_can_edit(state):
  # hardwared can publish every five 150 ms poll timeouts in the absence of Panda data.
  end = time.monotonic_ns()
  for i in range(20):
    now = end - (19 - i) * 750_000_000
    msg = messaging.new_message("deviceState", valid=True, logMonoTime=now)
    state.sm.update_msgs(now * 1e-9, [msg.as_reader()])
  assert not state.sm.seen["pandaStates"]
  assert state.sm.alive["deviceState"] and not state.sm.freq_ok["deviceState"]
  assert setting.save_offset_choice(state, True)
  assert setting.offset_status(state) == "Requested next drive"


def test_ready_offroad_mode_can_select_next_drive(state):
  params = state.params
  params.put_bool("OpenpilotEnabledToggle", True, block=True)
  ready = {"pandaType": "cuatro", "ignitionLine": True, "ignitionCan": True, "hondaInsightGasOffsetSupported": True}
  now = publish(state, started=True, pandas=[ready])
  set_drive_phase(params, True)

  def confirm_phase(started):
    # Feed the same Panda at 10 Hz throughout. Only the comma's drive state changes.
    nonlocal now
    for tick in range(5):
      now += 100_000_000
      panda = messaging.new_message("pandaStates", 1, valid=True, logMonoTime=now)
      panda.pandaStates = [ready]
      events = [panda.as_reader()]
      if tick == 4:
        msg = messaging.new_message("deviceState", valid=True, logMonoTime=now)
        msg.deviceState.started = started
        events.append(msg.as_reader())
      state.sm.update_msgs(now * 1e-9, events)
    set_drive_phase(params, started)

  def verify_latch(enabled):
    assert params.get(SESSION)["requested"] is enabled
    allowed, _ = drive.requested_configuration(params, "mici", lambda: state.sm["pandaStates"][0].hondaInsightGasOffsetSupported)
    cp, _ = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=allowed)
    drive.seal_configuration(params, cp)
    assert drive.selected(cp) is enabled
    assert params.get(SESSION)["effective"] is enabled

  params.put_bool("OffroadMode", True, block=True)
  assert not setting.save_offset_choice(state, True)  # still waiting for the comma to transition
  confirm_phase(False)
  assert setting.offset_status(state) == "Off next drive"
  assert setting.save_offset_choice(state, True)
  assert setting.offset_status(state) == "Requested next drive"

  params.put_bool("OffroadMode", False, block=True)
  confirm_phase(True)
  verify_latch(True)
  assert not setting.save_offset_choice(state, False)
  assert params.get_bool(PREFERENCE)
  assert params.get(SESSION)["effective"] is True

  params.put_bool("OffroadMode", True, block=True)
  confirm_phase(False)
  assert setting.offset_status(state) == "Requested next drive"
  assert setting.save_offset_choice(state, False)
  assert setting.offset_status(state) == "Off next drive"

  params.put_bool("OffroadMode", False, block=True)
  confirm_phase(True)
  verify_latch(False)
  assert not setting.save_offset_choice(state, True)
  assert not params.get_bool(PREFERENCE)
  assert params.get("OnroadCycleRequested") is None


def test_manager_and_local_onroad_state_each_veto_edits(state):
  publish(state)
  assert setting.offset_offroad(state)
  assert not state.params.get_bool(PREFERENCE)
  assert setting.save_offset_choice(state, True)
  assert not setting.save_offset_choice(state, 0)
  state.params.remove("IsOffroad")
  assert not setting.save_offset_choice(state, False)
  state.params.put_bool("IsOffroad", False, block=True)
  assert not setting.save_offset_choice(state, False)
  state.params.put_bool("IsOffroad", True, block=True)
  state.params.put(SESSION, {"requested": True, "effective": False}, block=True)
  assert not setting.save_offset_choice(state, False)
  state.params.remove(SESSION)
  assert setting.save_offset_choice(state, False)
  assert not state.params.get_bool(PREFERENCE)
  assert state.params.get("OnroadCycleRequested") is None


def test_stationary_disengaged_onroad_cannot_edit_even_with_old_manager_flag(state):
  now = publish(state, started=True)
  cs = messaging.new_message("carState", valid=True, logMonoTime=now)
  cs.carState.standstill = True
  cs.carState.vEgo = 0
  sd = messaging.new_message("selfdriveState", valid=True, logMonoTime=now)
  sd.selfdriveState.enabled = False
  state.sm.update_msgs(now * 1e-9, [cs.as_reader(), sd.as_reader()])
  assert state.params.get("IsOffroad") is True
  assert not setting.save_offset_choice(state, True)
  assert not state.params.get_bool(PREFERENCE)


@pytest.mark.parametrize("case", ["device", "fingerprint", "brand", "bundle", "unidentified"])
def test_wrong_device_or_vehicle_rejects_even_a_direct_save(state, monkeypatch, case):
  publish(state)
  if case == "device":
    monkeypatch.setattr(setting.HARDWARE, "get_device_type", lambda: "tici")
  elif case == "fingerprint":
    state.CP.carFingerprint = CAR.HONDA_ACCORD
  elif case == "brand":
    state.CP.brand = "toyota"
  elif case == "bundle":
    state.params.put("CarPlatformBundle", {"platform": CAR.HONDA_ACCORD, "brand": "honda"}, block=True)
  else:
    state.CP = None
  assert not setting.offset_vehicle(state)
  assert not setting.save_offset_choice(state, True)


def test_manager_transition_and_ui_edit_serialize(state, monkeypatch):
  publish(state)
  assert setting.offset_offroad(state)
  manager_owns_lock, writer_arrived, finish_transition = Event(), Event(), Event()
  put_bool, lock = state.params.put_bool, setting.offset_settings_lock

  def pause_manager(key, value, **kwargs):
    if key == "IsOffroad" and value is False:
      manager_owns_lock.set()
      assert finish_transition.wait(5)
    return put_bool(key, value, **kwargs)

  @contextmanager
  def signal_edit(params):
    writer_arrived.set()
    with lock(params):
      yield

  monkeypatch.setattr(state.params, "put_bool", pause_manager)
  monkeypatch.setattr(setting, "offset_settings_lock", signal_edit)
  with ThreadPoolExecutor(max_workers=2) as pool:
    transition = pool.submit(set_drive_phase, state.params, True)
    assert manager_owns_lock.wait(5)
    edit = pool.submit(setting.save_offset_choice, state, True)
    try:
      assert writer_arrived.wait(5)
    finally:
      finish_transition.set()
    transition.result(timeout=5)
    assert not edit.result(timeout=5)
  assert state.params.get(SESSION)["requested"] is False
  assert not state.params.get_bool(PREFERENCE)


@pytest.mark.parametrize(("case", "current"), [
  ("old-cp", "Waiting for car identification"), ("missing-cp", "Waiting for car identification"),
  ("invalid-cp", "Waiting for car identification"), ("baseline", "Baseline this drive"),
  ("unavailable", "Baseline this drive (setup unavailable)"), ("factory", "Baseline this drive (factory ACC)"),
  ("panda-mismatch", "Offset selected, waiting for Panda"), ("panda-unsigned", "Offset selected, waiting for Panda"),
  ("panda-stale", "Offset selected, waiting for Panda"), ("ready", "Offset this drive"),
])
def test_current_status_compares_this_drives_identification_and_actual_panda(state, case, current):
  enrolled = case.startswith("panda-") or case == "ready"
  cp = car_params(enrolled=enrolled, factory=(case == "factory"))
  state.params.put_bool(PREFERENCE, case != "baseline", block=True)
  set_drive_phase(state.params, True)
  # An independent edit of the next-drive preference cannot change current mode.
  state.params.put_bool(PREFERENCE, not enrolled, block=True)
  panda = {"pandaType": "cuatro", "hondaInsightGasOffsetSupported": case != "panda-unsigned",
           "safetyModel": "hondaBosch", "safetyParam": 0 if case == "panda-mismatch" else cp.safetyConfigs[0].safetyParam}
  now = publish(state, started=True, pandas=[panda], stale="pandaStates" if case == "panda-stale" else "")
  if case != "missing-cp":
    timestamp = now if case != "old-cp" else state.sm["deviceState"].startedMonoTime - 1
    msg = messaging.new_message("carParams", valid=case != "invalid-cp", logMonoTime=timestamp)
    msg.carParams = cp
    state.sm.update_msgs(now * 1e-9, [msg.as_reader()])
  expected_preference = "Off next drive" if enrolled else "Requested next drive"
  assert setting.offset_status(state) == f"{current}\n{expected_preference}"


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires raylib rendering")
def test_comma4_page_rolls_back_an_edit_if_drive_starts_before_release(gui, state, monkeypatch):
  from openpilot.selfdrive.ui.sunnypilot.mici.layouts.honda_longitudinal import HondaLongitudinalLayout, InsightGasOffsetControl
  from openpilot.selfdrive.ui.ui_state import ui_state
  from openpilot.system.ui.lib.application import MousePos

  app, _ = gui
  state.params.put_bool("OffroadMode", True, block=True)
  publish(state, pandas=[{"pandaType": "cuatro", "ignitionLine": True, "ignitionCan": True}])
  for key in ("params", "CP", "sm"):
    monkeypatch.setattr(ui_state, key, getattr(state, key))
  page = HondaLongitudinalLayout()
  app.push_widget(page)
  draw(page)
  control = next(item for item in page._scroller.items if isinstance(item, InsightGasOffsetControl))
  draw(control)
  assert control.is_visible and control.enabled
  assert not control._checked and control.get_value() == "Off next drive"
  control._handle_mouse_release(MousePos(10, 10))
  draw(control)
  assert control._checked and control.get_value() == "Requested next drive"
  set_drive_phase(state.params, True)
  assert not control.enabled
  control._handle_mouse_release(MousePos(10, 10))
  assert control._checked and state.params.get_bool(PREFERENCE)
  state.CP.carFingerprint = CAR.HONDA_ACCORD
  assert not control.is_visible


def test_sunnylink_cannot_write_or_restore_offset_authority(tmp_path, monkeypatch):
  import base64
  from types import SimpleNamespace
  from openpilot.common.params import Params
  from openpilot.sunnypilot.sunnylink import utils
  from openpilot.sunnypilot.sunnylink.athena import sunnylinkd
  from openpilot.sunnypilot.sunnylink.backups.manager import BackupManagerSP

  params = Params(str(tmp_path / 'params'))
  monkeypatch.setattr(sunnylinkd, 'params', params)
  monkeypatch.setattr(utils, 'Params', lambda: params)
  writes = {key: base64.b64encode(raw).decode() for key, raw in (
    ('HondaInsightGasOffset', b'1'), ('IsOffroad', b'1'), ('IsEngaged', b'0'), ('HondaInsightGasOffsetSession', b'{"effective":true}'),
    ('HondaInsightGasOffsetLearners', b'{"HondaGasFactorParams":0.9}'), ('ModelManager_SelectionState', b'{"state":"selected"}'),
  )}
  sunnylinkd.saveParams(writes)
  assert all(params.get(key) is None for key in writes)
  backup = {**writes, 'ModelManager_ActiveBundleChestnut': base64.b64encode(b'{"ref":"big-nav-v2"}').decode(),
            'HondaLiveLearningGas': base64.b64encode(b'1').decode()}
  BackupManagerSP._apply_config(SimpleNamespace(params=params), backup)
  assert all(params.get(key) is None for key in writes)
  assert params.get('ModelManager_ActiveBundleChestnut') is None
  assert params.get('HondaLiveLearningGas') is True
