"""Persist through card's normal shutdown, then start each drive in a fresh process."""
from multiprocessing import get_context
from types import SimpleNamespace
from unittest.mock import patch

from opendbc.car.honda.carcontroller import GAS_LEARNER_DEFAULTS, INSIGHT_GAS_LEARNERS
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.test_insight_atm import eps, startup
from openpilot.common.params import ParamKeyFlag, Params
from openpilot.selfdrive.car.card import Car
from openpilot.sunnypilot.selfdrive.car import insight_gas_offset_drive as drive
from openpilot.sunnypilot.selfdrive.car import live_gas_reset


def run_drive(boot, experimental, expected, learned):
  params = Params()
  with patch.object(drive, "_boot_id", return_value=boot):
    drive.set_drive_phase(params, True)
    enroll, _ = drive.requested_configuration(params, "mici", read_support=lambda: True)
    cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=enroll)
    ci = CarInterface(cp, sp)
    drive.seal_configuration(params, cp)
  assert ci.CC.insight_gas_offset is experimental
  assert (ci.CC.gasfactor, ci.CC.gasalpha, ci.CC.windfactor) == expected

  def end_drive():
    ci.CC.gasfactor, ci.CC.gasalpha, ci.CC.windfactor = learned
    raise KeyboardInterrupt  # manager stops card with SIGINT

  car = SimpleNamespace(CI=ci, params_thread=lambda event: event.wait(), step=end_drive)
  try:
    Car.card_thread(car)
  except KeyboardInterrupt:
    pass


def test_profiles_survive_next_drive_and_reboot(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  params = Params()
  params.put_bool("OpenpilotEnabledToggle", True, block=True)
  keys = ("HondaGasFactorParams", "HondaGasAlphaParams", "HondaWindFactorParams")
  normal = (0.47, 0.24, 1.26)
  experiment = (0.68, 0.12, 1.08)
  for key, value in zip(keys, normal, strict=True):
    params.put(key, value, block=True)
  # The reset service writes both a request and status. Neither may change on switching.
  params.put(live_gas_reset.STATUS, "previous reset status", block=True)

  def start_card(boot, on, before, after):
    process = get_context("spawn").Process(target=run_drive, args=(boot, on, before, after))
    process.start()
    process.join(30)
    if process.is_alive():
      process.terminate()
      process.join()
      raise AssertionError("card did not exit")
    assert process.exitcode == 0

  def cycle(on, before, after, boot):
    with patch.object(drive, "_boot_id", return_value=boot):
      drive.set_drive_phase(params, False)
    params.put_bool(drive.PREFERENCE, on, block=True)
    start_card(boot, on, before, after)
    assert params.get(live_gas_reset.REQUEST) is None
    assert params.get(live_gas_reset.STATUS) == "previous reset status"

  cycle(True, tuple(GAS_LEARNER_DEFAULTS[k] for k in keys), experiment, "first-boot")
  assert tuple(params.get(k) for k in keys) == normal
  saved = params.get(INSIGHT_GAS_LEARNERS)
  assert tuple(saved[k] for k in keys) == experiment

  updated_normal = (0.48, 0.25, 1.27)
  cycle(False, normal, updated_normal, "first-boot")
  assert params.get(INSIGHT_GAS_LEARNERS) == saved
  cycle(True, experiment, experiment, "first-boot")
  assert tuple(params.get(k) for k in keys) == updated_normal

  # A reboot starts a new manager and card process over the same persistent store.
  for flag in (ParamKeyFlag.CLEAR_ON_MANAGER_START, ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION,
               ParamKeyFlag.CLEAR_ON_OFFROAD_TRANSITION, ParamKeyFlag.CLEAR_ON_IGNITION_ON):
    params.clear_all(flag)
  assert params.get_bool(drive.PREFERENCE)
  start_card("next-boot", True, experiment, experiment)
  assert params.get(drive.SESSION)["boot"] == "next-boot"
  assert tuple(params.get(k) for k in keys) == updated_normal
