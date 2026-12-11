import pytest

from opendbc.car import car_helpers, gen_empty_fingerprint
from opendbc.car.honda.tests.test_insight_atm import eps, startup
from opendbc.car.honda.values import CAR, insight_gas_offset_enabled
from opendbc.car.structs import CarParams


@pytest.mark.parametrize("enabled,car,exact,fixed,source", [
  (True, CAR.HONDA_INSIGHT, True, CAR.HONDA_INSIGHT, "fw"),
  (True, CAR.HONDA_INSIGHT, False, CAR.HONDA_INSIGHT, "fixed"),
  (True, CAR.HONDA_CIVIC, True, CAR.HONDA_INSIGHT, "fixed"),
  (True, None, True, CAR.HONDA_INSIGHT, "fixed"),
  (False, CAR.HONDA_INSIGHT, True, CAR.HONDA_INSIGHT, "fixed"),
  (True, CAR.HONDA_INSIGHT, True, CAR.HONDA_CIVIC, "fixed"),
  (True, CAR.HONDA_INSIGHT, True, None, "fw"),  # FINGERPRINT environment selection
])
def test_forced_selection_needs_independent_evidence(monkeypatch, enabled, car, exact, fixed, source):
  monkeypatch.setenv("FINGERPRINT", CAR.HONDA_INSIGHT)
  monkeypatch.delenv("SKIP_FW_QUERY", raising=False)
  monkeypatch.setattr(car_helpers, "can_fingerprint", lambda _: (None, gen_empty_fingerprint()))
  monkeypatch.setattr(car_helpers, "get_vin", lambda *_: (0, 1, "19XZE4F52NE000001"))
  monkeypatch.setattr(car_helpers, "get_present_ecus", lambda *_: set())
  monkeypatch.setattr(car_helpers, "get_fw_versions_ordered", lambda *_: [eps()])
  monkeypatch.setattr(car_helpers, "match_fw_to_car", lambda *_: (exact, {car} if car is not None else set()))
  ci = car_helpers.get_car(list, lambda _: None, lambda _: None, True, False, fixed_fingerprint=fixed,
                           init_params_list_sp=[{"InsightGasOffsetDriveEnabled": enabled}])
  assert ci.CP.carFingerprint == (fixed or CAR.HONDA_INSIGHT)
  assert ci.CP.fingerprintSource == getattr(CarParams.FingerprintSource, source)
  assert insight_gas_offset_enabled(ci.CP) == (source == "fw")
  assert getattr(ci.CC, "insight_gas_offset", False) == (source == "fw")


@pytest.mark.parametrize("previously_enrolled", [False, True])
def test_manual_identity_cache_only_confirms_a_previously_enrolled_cp(monkeypatch, previously_enrolled):
  monkeypatch.delenv("DISABLE_FW_CACHE", raising=False)
  monkeypatch.delenv("SKIP_FW_QUERY", raising=False)
  cached, _ = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=previously_enrolled)
  cached.carVin = "19XZE4F52NE000001"
  monkeypatch.setattr(car_helpers, "can_fingerprint", lambda _: (None, gen_empty_fingerprint()))
  monkeypatch.setattr(car_helpers, "match_fw_to_car", lambda *_: (True, {CAR.HONDA_INSIGHT}))
  ci = car_helpers.get_car(list, lambda _: None, lambda _: None, True, False, cached_params=cached,
                           fixed_fingerprint=CAR.HONDA_INSIGHT, init_params_list_sp=[{"InsightGasOffsetDriveEnabled": True}])
  assert insight_gas_offset_enabled(ci.CP) is previously_enrolled
