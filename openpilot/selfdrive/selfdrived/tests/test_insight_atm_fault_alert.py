"""The live ATM interlock detail reaches only the selected Insight's temporary steering alerts."""
import os
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from opendbc.car.honda.values import ATM_EPS_VERSION, CAR, HondaFlags
from openpilot.selfdrive.selfdrived import events as ev
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps import atm_fault_text


def steering_alert(cp, kind, soft_disable_time=300):
  events = ev.Events()
  events.add(ev.EventName.steerTempUnavailable)
  alert, = events.create_alerts([kind], [cp, None, None, False, soft_disable_time, None])
  return alert


def vehicle(selected=True):
  return structs.CarParams.new_message(brand="honda", carFingerprint=CAR.HONDA_INSIGHT, steerControlType="angle" if selected else "torque",
                                       flags=int(HondaFlags.MEPS_ANGLE_MODE) if selected else 0,
                                       carFw=[{"ecu": "eps", "address": 0x18da30f1, "fwVersion": ATM_EPS_VERSION}])


@pytest.fixture
def publisher(tmp_path, monkeypatch):
  path = str(tmp_path / "fault")
  reader = atm_fault_text.read_fault_text
  monkeypatch.setattr(atm_fault_text, "read_fault_text", lambda: reader(path))
  return atm_fault_text.FaultTextPublisher(path)


@pytest.mark.parametrize("fault,build,expected", [
  ("unknown_build", 0x17, "EPS firmware build 0x17 is newer than this openpilot: update openpilot"),
  ("unsupported_build", 0x14, "EPS firmware build 0x14 is not supported: flash build 0x15 or newer"),
  ("inactive_mode", 0x15, "EPS is not in angle mode yet: re-engage"),
  ("angle_fault (TARGET_HELD)", 0x15, "EPS angle fault: target_held"),
  ("loop_not_running (AUTHORITY_ZERO)", 0x15, "EPS angle loop did not start: authority_zero"),
  ("no_status", 0, "EPS firmware is not reporting (no 0x6A4)"),
])
def test_selected_atm_reports_its_interlock_reason(publisher, fault, build, expected):
  publisher.update(SimpleNamespace(enabled=True, fault=fault, build_id=build))
  for kind, timeout, cls in [(ev.ET.NO_ENTRY, 300, ev.NoEntryAlert), (ev.ET.SOFT_DISABLE, 300, ev.SoftDisableAlert),
                             (ev.ET.SOFT_DISABLE, 10, ev.ImmediateDisableAlert)]:
    alert = steering_alert(vehicle(), kind, timeout)
    assert isinstance(alert, cls)
    assert expected in (alert.alert_text_1, alert.alert_text_2)


def test_healthy_stale_and_unselected_modes_show_generic_alerts(publisher):
  status = SimpleNamespace(enabled=True, fault="lost", build_id=0x15)
  publisher.update(status)
  alert = steering_alert(vehicle(), ev.ET.NO_ENTRY)
  assert "EPS firmware status lost" in (alert.alert_text_1, alert.alert_text_2)
  other = steering_alert(vehicle(selected=False), ev.ET.NO_ENTRY)
  assert "Steering Temporarily Unavailable" in (other.alert_text_1, other.alert_text_2)

  old = os.stat(publisher.path).st_mtime - atm_fault_text.MAX_AGE_S - 1
  os.utime(publisher.path, (old, old))
  stale = steering_alert(vehicle(), ev.ET.SOFT_DISABLE)
  assert stale.alert_text_2 == "Steering Assist Temporarily Unavailable"
  status.fault = ""
  publisher.update(status)
  clear = steering_alert(vehicle(), ev.ET.NO_ENTRY)
  assert "Steering Temporarily Unavailable" in (clear.alert_text_1, clear.alert_text_2)
