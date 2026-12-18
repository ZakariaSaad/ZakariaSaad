"""Parked settings for the Insight ACC gas encoding."""
from opendbc.car.honda.values import CAR
from openpilot.common.hardware import HARDWARE
from openpilot.sunnypilot.selfdrive.car.insight_gas_offset_drive import (
  PREFERENCE, SESSION, device_state_current, offset_settings_lock, panda_ready, selected,
)
from openpilot.sunnypilot.selfdrive.car.honda_longitudinal import confirmed_vehicle_identity, get_selected_car_identity


def offset_vehicle(state):
  present, platform, brand = get_selected_car_identity(state.params)
  return (HARDWARE.get_device_type() == "mici" and
          confirmed_vehicle_identity(state.CP, platform, brand, selection_present=present) == (CAR.HONDA_INSIGHT, "honda"))


def offset_offroad(state):
  sm = state.sm
  return (device_state_current(sm) and not sm["deviceState"].started and
          state.params.get("IsOffroad") is True and state.params.get(SESSION) is None)


def save_offset_choice(state, value):
  with offset_settings_lock(state.params):
    if type(value) is not bool or not offset_offroad(state) or not offset_vehicle(state):
      return False
    state.params.put_bool(PREFERENCE, value, block=True)
    return state.params.get(PREFERENCE) is value


def offset_status(state):
  """The checkbox is the preference. Only this drive's CarParams can report enrollment."""
  next_drive = "Requested next drive" if state.params.get_bool(PREFERENCE) else "Off next drive"
  if offset_offroad(state):
    return next_drive

  sm = state.sm
  if not device_state_current(sm) or not sm["deviceState"].started:
    return f"Waiting for drive state\n{next_drive}"
  if not sm.seen["carParams"] or not sm.valid["carParams"] or sm.logMonoTime["carParams"] < sm["deviceState"].startedMonoTime:
    return f"Waiting for car identification\n{next_drive}"

  cp = sm["carParams"]
  session = state.params.get(SESSION)
  if selected(cp):
    ready = sm.all_checks(["pandaStates"]) and panda_ready(cp, sm["pandaStates"])
    current = "Offset this drive" if ready else "Offset selected, waiting for Panda"
  elif not cp.openpilotLongitudinalControl:
    current = "Baseline this drive (factory ACC)"
  elif isinstance(session, dict) and session.get("requested") is True:
    current = "Baseline this drive (setup unavailable)"
  else:
    current = "Baseline this drive"
  return f"{current}\n{next_drive}"
