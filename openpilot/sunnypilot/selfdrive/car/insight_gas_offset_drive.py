"""Freeze the owner's off-road preference and the actual admission decision for this drive."""
import fcntl
import time
from contextlib import contextmanager
from pathlib import Path

from opendbc.car.honda.values import insight_gas_offset_enabled as selected
from opendbc.car.structs import car
from openpilot.cereal import log, messaging

PREFERENCE = "HondaInsightGasOffset"
SESSION = "HondaInsightGasOffsetSession"
PANDA_MAX_AGE_NS = 1_000_000_000  # same as pandaStates' 10 missed samples


@contextmanager
def offset_settings_lock(params):
  # Keep the lock outside the key directory: clear_all removes unregistered keys.
  with (Path(params.get_param_path()).parent / ".insight-gas-offset.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def _boot_id():
  try:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
  except OSError:
    return None


def device_state_current(sm):
  # hardwared can publish more slowly off-road while waiting for Panda messages.
  return sm.seen["deviceState"] and sm.alive["deviceState"] and sm.valid["deviceState"]


def set_drive_phase(params, started):
  # The UI writer takes the same lock and checks IsOffroad inside it.
  with offset_settings_lock(params):
    params.put_bool("IsOffroad", not started, block=True)
    if not started:
      params.remove(SESSION)
      return
    session = params.get(SESSION)
    boot = _boot_id()
    if boot is None:
      return  # No reliable boot identity on this platform.
    if isinstance(session, dict) and session.get("boot") == boot:
      return  # Manager restarted mid-drive. Keep both the request and the decision.
    invalid_record = not isinstance(session, dict) and Path(params.get_param_path(SESSION)).exists()
    params.put(SESSION, {"boot": boot, "id": time.monotonic_ns(), "requested": not invalid_record and params.get(PREFERENCE) is True,
                         "effective": None}, block=True)


def _signed_cuatro(states):
  return len(states) == 1 and states[0].pandaType == log.PandaState.PandaType.cuatro and states[0].hondaInsightGasOffsetSupported


def current_panda_support():
  # The independent pandad signature check runs once per physical connection. Never
  # certify from a previous trip's params, an unversioned safetyParam echo, or a stale event.
  sock = messaging.sub_sock("pandaStates", conflate=True, timeout=750)
  msg = messaging.recv_one(sock)
  return bool(msg is not None and msg.valid and 0 <= time.monotonic_ns() - msg.logMonoTime <= PANDA_MAX_AGE_NS
              and _signed_cuatro(msg.pandaStates))


def requested_configuration(params, device_type, read_support=current_panda_support):
  """Return (permission to enroll in get_car, require uncached discovery)."""
  session = params.get(SESSION)
  if (device_type != "mici" or params.get("IsOffroad") is not False or not isinstance(session, dict) or
      not session.get("boot") or session["boot"] != _boot_id() or session.get("requested") is not True):
    return False, False
  if "effective" not in session:
    return False, False
  if session["effective"] is not None:
    return session["effective"] is True, False
  if not params.get_bool("OpenpilotEnabledToggle"):
    return False, False
  supported = read_support()
  return supported, supported


def seal_configuration(params, CP, expected_drive_id=None):
  """Card is the only writer of effective. Publish the decision before publishing CarParams."""
  effective = selected(CP)
  with offset_settings_lock(params):
    session = params.get(SESSION)
    if expected_drive_id is not None and (not isinstance(session, dict) or session.get("id") != expected_drive_id):
      raise RuntimeError("Drive ended during car identification")
    if (not isinstance(session, dict) or not session.get("boot") or session["boot"] != _boot_id() or
        params.get("IsOffroad") is not False):
      if effective:
        raise RuntimeError("Enrolled Insight has no active drive session")
      return
    if session.get("effective") is not None:
      if session["effective"] is not effective:
        raise RuntimeError("Insight gas offset configuration changed during drive")
      return
    if effective and session.get("requested") is not True:
      raise RuntimeError("Insight gas offset was not requested for this drive")
    params.put(SESSION, {**session, "effective": effective}, block=True)


def panda_ready(CP, states):
  return (_signed_cuatro(states) and states[0].safetyModel == CP.safetyConfigs[0].safetyModel and
          states[0].safetyParam == CP.safetyConfigs[0].safetyParam and states[0].alternativeExperience == CP.alternativeExperience)


def panda_readback(CP, states, current, frequency_ok=True):
  # A previous receipt cannot vouch for the board that is connected now.
  if not current or not selected(CP) or not panda_ready(CP, states):
    return False, False
  ps = states[0]
  authority = ps.controlsAllowedLongitudinal and not ps.safetyRxChecksInvalid and not ps.heartbeatLost
  return True, authority and frequency_ok


def update_readiness(CP, CI, sm, state, now_ns):
  # Use one receipt for both the published state and this cycle's CAN commands.
  stamp = sm.logMonoTime["pandaStates"]
  current = sm.valid["pandaStates"] and 0 < stamp <= now_ns <= stamp + PANDA_MAX_AGE_NS
  current = current and hasattr(CI.CS, "lowspeed_source")
  states = sm["pandaStates"]
  ready, authority = panda_readback(CP, states, current, sm.freq_ok["pandaStates"])
  CI.CC.insight_gas_offset_panda_ready = ready
  CI.CC.insight_gas_offset_panda_authority = authority
  if ready:
    # This latch only distinguishes startup from a subsequent loss. It
    # never grants permission to send a command.
    CI.CC.insight_gas_offset_confirmed = True
  elif (current and not getattr(CI.CC, "insight_gas_offset_confirmed", False) and selected(CP)
        and _signed_cuatro(states) and states[0].safetyModel == car.CarParams.SafetyModel.elm327
        and states[0].safetyParam in (0, 1) and states[0].alternativeExperience in (0, CP.alternativeExperience)
        and not sm["carControl"].enabled and not sm["carControl"].longActive):
    # pandad stays in ELM327 until card finishes CI.init and sets ControlsReady.
    # Block entry during that handshake without telling the driver to restart.
    state.carNotReady = True
  else:
    # Losing the profile suppresses both ACC messages. Disengage immediately.
    state.accFaulted = True
