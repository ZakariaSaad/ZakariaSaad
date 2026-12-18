from pathlib import Path
from unittest.mock import Mock

import pytest

from opendbc.car.honda.honda_meps_angle_mode import angle_mode
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import ATM_EPS_VERSION
from opendbc.sunnypilot.car.interfaces import setup_interfaces as setup_opendbc
from openpilot.common.params import ParamKeyFlag
from openpilot.sunnypilot.selfdrive.car.interfaces import initialize_params
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps import atm_settings
from openpilot.sunnypilot.system.params_migration import migrate_honda_angle_settings


def test_default_and_saved_angle_mode_are_sampled_before_controller_creation(params, car_factory):
  assert params.get_default_value("HondaMepsAngleMode") is True
  for setting in (None, False, True):
    if setting is not None:
      params.put_bool("HondaMepsAngleMode", setting, block=True)
    snapshot = initialize_params(params)
    cp, cp_sp = car_factory(versions=[ATM_EPS_VERSION], native_sp=False)
    setup_opendbc(CarInterface, cp, cp_sp, snapshot)
    ci = CarInterface(cp, cp_sp)
    assert angle_mode(ci.CP) is (setting is not False)
    assert str(ci.CP.steerControlType) == ("torque" if setting is False else "angle")
    params.put_bool("HondaMepsAngleMode", setting is False, block=True)
    assert angle_mode(ci.CP) is (setting is not False)


@pytest.mark.parametrize("value", [None, KeyError("unknown"), OSError("unavailable")])
def test_unreadable_startup_choice_uses_donor_default(value):
  params = Mock()
  if isinstance(value, Exception):
    params.get.side_effect = value
  else:
    params.get.return_value = value
  assert atm_settings.requested(params) is True


def test_legacy_angle_preference_survives_cleanup_without_clobbering_new_choice(params):
  old = Path(params.get_param_path("HondaClarityAngleMode"))
  old.write_bytes(b"0")
  migrate_honda_angle_settings(params)
  params.clear_all(ParamKeyFlag.CLEAR_ON_MANAGER_START)
  assert params.get("HondaMepsAngleMode") is False
  old.write_bytes(b"1")
  migrate_honda_angle_settings(params)
  assert params.get("HondaMepsAngleMode") is False


def test_invalid_legacy_inputs_do_not_block_other_migrations(params):
  Path(params.get_param_path("NrdrLatAngleRateLimit")).write_bytes(b"invalid")
  Path(params.get_param_path("NrdrMinSteerSpeed")).mkdir()
  Path(params.get_param_path("HondaClarityAngleMode")).write_bytes(b"0")
  migrate_honda_angle_settings(params)
  assert params.get("HondaEpsAngleRateLimit") is None
  assert params.get("HondaMinSteerSpeed") is None
  assert params.get("HondaMepsAngleMode") is False


@pytest.mark.parametrize("recorded", ["torque", "angle"])
def test_replay_reconstructs_recorded_angle_choice_and_respects_override(car_factory, recorded):
  from openpilot.selfdrive.test.process_replay.process_replay import generate_params_config

  cp, _ = car_factory(versions=[ATM_EPS_VERSION])
  cp.steerControlType = recorded
  assert generate_params_config(CP=cp)["HondaMepsAngleMode"] is (recorded == "angle")
  assert generate_params_config(CP=cp, custom_params={"HondaMepsAngleMode": False})["HondaMepsAngleMode"] is False


def test_live_angle_command_limits_refresh_each_second(params):
  now = 0
  prefs = atm_settings.ModifiedEpsPreferences(params, lambda: now)
  assert (prefs.current().min_steer_speed_mph, prefs.current().angle_rate_limit_deg_s) == (1, 170)
  params.put("HondaMinSteerSpeed", 0, block=True)
  params.put("HondaEpsAngleRateLimit", 55, block=True)
  now = 999_999_999
  assert prefs.current().min_steer_speed_mph == 1
  now += 1
  assert (prefs.current().min_steer_speed_mph, prefs.current().angle_rate_limit_deg_s) == (0, 55)
  params.put("HondaEpsAngleRateLimit", 200, block=True)
  now += 1_000_000_000
  assert prefs.current().angle_rate_limit_deg_s == 170


@pytest.mark.parametrize('change', [
  {'address': 0x18DA31F1}, {'subAddress': 1}, {'logging': True}, {'fwVersion': b'39990+TXM+A041\0\0'},
  {'fwVersion': ATM_EPS_VERSION[:-1]},
])
def test_tuning_requires_exact_eps_image(car_factory, change):
  from opendbc.car.honda.values import HondaFlags

  cp, _ = car_factory()
  cp.flags |= int(HondaFlags.MEPS_ANGLE_MODE)
  cp.steerControlType = 'angle'
  assert atm_settings.selected(cp)
  for k, v in change.items():
    setattr(cp.carFw[0], k, v)
  assert not atm_settings.insight_angle_image(cp)
  assert not atm_settings.selected(cp)
