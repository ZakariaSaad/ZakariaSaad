"""Honda longitudinal settings shared by the vehicle pages and parked learner reset."""
from pathlib import Path

from opendbc.car.honda.values import CAR, HondaFlags


MVL_DESCRIPTION = (
  "Saves the MVL selection for the next drive on supported Hondas. " +
  "With openpilot longitudinal control, both choices use the same planner and gas and wind learning. " +
  "Change while parked."
)


def confirmed_vehicle_identity(CP, fingerprint=None, brand=None, *, selection_present=None):
  if CP is None:
    return None
  detected_fingerprint = str(getattr(CP, "carFingerprint", "") or "")
  detected_brand = str(getattr(CP, "brand", "") or "").lower()
  selected_fingerprint = str(fingerprint or "")
  selected_brand = str(brand or "").lower()
  if selection_present is None:
    selection_present = fingerprint is not None or brand is not None
  if not detected_fingerprint or not detected_brand:
    return None
  if selection_present:
    if not selected_fingerprint or not selected_brand:
      return None
    if selected_fingerprint != detected_fingerprint or selected_brand != detected_brand:
      return None
  return detected_fingerprint, detected_brand


def get_selected_car_identity(params):
  bundle = params.get("CarPlatformBundle")
  present = bundle is not None
  if bundle is None:
    try:
      present = Path(params.get_param_path("CarPlatformBundle")).is_file()
    except (AttributeError, OSError, TypeError, ValueError):
      present = False
  if isinstance(bundle, dict):
    return present, str(bundle.get("platform") or ""), str(bundle.get("brand") or "")
  return present, "", ""


def live_gas_available(CP, CP_SP, params):
  present, fingerprint, brand = get_selected_car_identity(params)
  identity = confirmed_vehicle_identity(CP, fingerprint, brand, selection_present=present)
  return bool(identity is not None and identity[1] == "honda" and identity[0] in CAR and CP_SP is not None)


def save_live_gas_choice(state, value):
  if (type(value) is not bool or not state.is_offroad()
      or not live_gas_available(state.CP, state.CP_SP, state.params)):
    return False
  state.params.put_bool("HondaLiveLearningGas", value, block=True)
  state.params.put_bool("OnroadCycleRequested", True)
  return True


def live_gas_status(CP, params, *, is_offroad):
  selected = params.get_bool("HondaLiveLearningGas")
  next_drive = "On next drive" if selected else "Off next drive"
  if is_offroad:
    return next_drive
  active = bool(getattr(CP, "brand", "") == "honda" and getattr(CP, "openpilotLongitudinalControl", False)
                and CP.flags & HondaFlags.MVL_LONGITUDINAL)
  current = "On this drive" if active else "Off this drive"
  return current if active == selected else f"{current}\n{next_drive}"


def save_stock_choice(state, value):
  """Comma 4 counterpart of the target's existing Honda factory-ACC control."""
  if (type(value) is not bool or not state.is_offroad()
      or not live_gas_available(state.CP, state.CP_SP, state.params)):
    return False
  state.params.put_bool("HondaEnforceStockLongitudinal", value, block=True)
  # Match the existing Honda page: the Bosch controller owns its radar
  # hand-back, while Nidec uses the normal cycle request.
  if not getattr(state.CP, "alphaLongitudinalAvailable", False):
    state.params.put_bool("OnroadCycleRequested", True)
  return True
