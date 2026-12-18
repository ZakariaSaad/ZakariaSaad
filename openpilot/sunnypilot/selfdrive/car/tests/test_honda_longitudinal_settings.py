"""Honda longitudinal startup and parked settings."""
from types import SimpleNamespace
import time

import pytest

from opendbc.car.honda.values import CAR, HondaFlags
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car.honda_longitudinal import (
  live_gas_available, live_gas_status, save_live_gas_choice, save_stock_choice,
)


@pytest.fixture
def params(tmp_path):
  return Params(str(tmp_path / "params"))


def cp(*, mvl=False, long=True, brand="honda", fingerprint=CAR.HONDA_INSIGHT):
  return SimpleNamespace(brand=brand, carFingerprint=fingerprint, openpilotLongitudinalControl=long,
                         flags=int(HondaFlags.MVL_LONGITUDINAL) if mvl else 0)


def state(params, *, parked=True, CP=None):
  return SimpleNamespace(params=params, CP=CP or cp(), CP_SP=SimpleNamespace(),
                         is_offroad=lambda: parked, ignition=True, engaged=not parked)


@pytest.mark.parametrize("stored", [None, False, True])
def test_startup_snapshot_preserves_choice_without_writing_before_identification(params, stored):
  from openpilot.sunnypilot.selfdrive.car.interfaces import initialize_params
  if stored is not None:
    params.put_bool("HondaLiveLearningGas", stored, block=True)
  values = {key: value for entry in initialize_params(params) for key, value in entry.items()}
  assert values["HondaLiveLearningGas"] is (True if stored is None else stored)
  assert "HondaBoschARadar" not in values
  assert params.get("HondaLiveLearningGas") is stored


@pytest.mark.parametrize("brand,fingerprint,stored,expected", [
  ("honda", CAR.HONDA_INSIGHT, None, True), ("honda", CAR.HONDA_INSIGHT, False, False), ("honda", CAR.HONDA_INSIGHT, True, True),
  ("toyota", "", None, None), ("honda", CAR.HONDA_CIVIC, None, None),
])
def test_identified_honda_initializes_missing_choice_only(params, monkeypatch, brand, fingerprint, stored, expected):
  from openpilot.sunnypilot.selfdrive.car import interfaces
  if stored is not None:
    params.put_bool("HondaLiveLearningGas", stored, block=True)
  for name in ("_enforce_torque_lateral_control",
               "_initialize_neural_network_lateral_control", "_initialize_intelligent_cruise_button_management",
               "_initialize_torque_lateral_control", "_cleanup_unsupported_params"):
    monkeypatch.setattr(interfaces, name, lambda *args, **kwargs: None)
  monkeypatch.setattr(interfaces.STATSLOGSP, "raw", lambda *args, **kwargs: None)
  CI = SimpleNamespace(CP=SimpleNamespace(brand=brand, carFingerprint=fingerprint, carFw=[], to_dict=dict), CP_SP=SimpleNamespace())
  interfaces.setup_interfaces(CI, params)
  assert params.get("HondaLiveLearningGas") is expected


def test_parked_ready_stock_cache_can_save_next_drive_without_changing_authority(params):
  current = state(params, CP=cp(long=False))
  current.params.put_bool("HondaLiveLearningGas", True, block=True)
  assert current.ignition and current.is_offroad()
  assert save_live_gas_choice(current, False)
  assert params.get_bool("HondaLiveLearningGas") is False
  deadline = time.monotonic() + 1.0
  while not params.get_bool("OnroadCycleRequested") and time.monotonic() < deadline:
    time.sleep(0.01)
  assert params.get_bool("OnroadCycleRequested") is True
  assert current.CP.openpilotLongitudinalControl is False
  assert current.CP.flags == 0
  assert live_gas_status(current.CP, params, is_offroad=True) == "Off next drive"


def test_saved_off_does_not_clear_active_mvl_flag(params):
  current = state(params, CP=cp(mvl=True))
  assert save_live_gas_choice(current, False)
  assert current.CP.flags == HondaFlags.MVL_LONGITUDINAL
  assert live_gas_status(current.CP, params, is_offroad=False) == "On this drive\nOff next drive"


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_live_choice_rejects_nonboolean(params, value):
  assert not save_live_gas_choice(state(params), value)
  assert params.get("HondaLiveLearningGas") is None


def test_onroad_choice_rejected_without_side_effect(params):
  assert not save_live_gas_choice(state(params, parked=False), False)
  assert params.get("HondaLiveLearningGas") is None
  assert params.get("OnroadCycleRequested") is None


@pytest.mark.parametrize("bundle", [{}, {"platform": CAR.HONDA_INSIGHT},
                                    {"platform": CAR.HONDA_CIVIC, "brand": "honda"}, []])
def test_mismatched_or_incomplete_selection_rejected(params, bundle):
  params.put("CarPlatformBundle", bundle, block=True)
  assert not live_gas_available(cp(), SimpleNamespace(), params)


def test_matching_selection_and_cached_stock_identity_accepted(params):
  params.put("CarPlatformBundle", {"platform": CAR.HONDA_INSIGHT, "brand": "honda"}, block=True)
  assert live_gas_available(cp(long=False), SimpleNamespace(), params)
  assert not live_gas_available(None, SimpleNamespace(), params)
  assert not live_gas_available(cp(), None, params)


def test_malformed_physical_selection_is_not_missing(params):
  from pathlib import Path
  Path(params.get_param_path("CarPlatformBundle")).write_text("invalid JSON")
  assert not live_gas_available(cp(), SimpleNamespace(), params)


def test_comma4_stock_choice_uses_existing_bosch_handover_contract(params):
  current = state(params)
  current.CP.alphaLongitudinalAvailable = True
  params.put_bool("HondaEnforceStockLongitudinal", True, block=True)
  assert save_stock_choice(current, False)
  assert not params.get_bool("HondaEnforceStockLongitudinal")
  assert current.CP.openpilotLongitudinalControl
  assert params.get("OnroadCycleRequested") is None


def test_comma4_stock_choice_rejects_onroad_edits(params):
  params.put_bool("HondaEnforceStockLongitudinal", True, block=True)
  assert not save_stock_choice(state(params, parked=False), False)
  assert params.get_bool("HondaEnforceStockLongitudinal")


def test_other_honda_cannot_change_insight_preferences(params):
  current = state(params, CP=cp(fingerprint=CAR.HONDA_CIVIC))
  assert not save_live_gas_choice(current, True)
  assert not save_stock_choice(current, True)
  assert params.get("HondaLiveLearningGas") is None
  assert params.get("HondaEnforceStockLongitudinal") is None
