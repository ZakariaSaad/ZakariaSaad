from pathlib import Path

import pytest

from openpilot.cereal import log
from openpilot.common.params import Params, ParamKeyFlag
from openpilot.sunnypilot.selfdrive.car.insight_gas_offset_drive import SESSION, requested_configuration, set_drive_phase
from openpilot.sunnypilot.system.params_migration import migrate_honda_angle_settings, run_migration


def boot(params):
  migrate_honda_angle_settings(params)
  for flag in (ParamKeyFlag.CLEAR_ON_MANAGER_START, ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION,
               ParamKeyFlag.CLEAR_ON_OFFROAD_TRANSITION, ParamKeyFlag.CLEAR_ON_IGNITION_ON):
    params.clear_all(flag)
  run_migration(params)
  for key in params.all_keys():
    default = params.get_default_value(key)
    if default is not None and params.get(key) is None:
      params.put(key, default, block=True)


@pytest.mark.parametrize("upgrading", [False, True])
def test_repeated_boot_and_learners(tmp_path, upgrading):
  params = Params(str(tmp_path / "params"))
  from opendbc.car.honda.carcontroller import load_gas_learners
  experimental = {"HondaGasFactorParams": 0.62, "HondaGasAlphaParams": 0.15, "HondaWindFactorParams": 0.8}
  saved = {"HondaInsightGasOffsetLearners": experimental, "HondaWindFactorParams": 1.04,
           "HondaGasFactorParams": 0.94, "HondaGasAlphaParams": -0.03, "LivePitchOffset": 0.0012,
           "HondaInsightGasOffset": True, "HondaLiveLearningGas": True, "HondaMinSteerSpeed": 2,
           "NrdrClarityAngleLookaheadMs": 340, "Blendful": True, "NavigationEnabled": True}
  if upgrading:
    for key, value in saved.items():
      params.put(key, value, block=True)
    # Current settings take precedence over an earlier name, even when both are present.
    for key, raw in (("HondaClarityAngleMode", b"0"), ("NrdrLatAngleRateLimit", b"135"), ("NrdrMinSteerSpeed", b"6"),
                     ("HondaEpsFirmwareDriveConfig", b'{"selected":true}'), ("NavigationModelDrivingEnabled", b"1")):
      Path(params.get_param_path(key)).write_bytes(raw)
    params.put(SESSION, {"boot": "old", "requested": True, "effective": True}, block=True)

  for _ in range(2):
    boot(params)
    assert params.get("HondaMepsAngleMode") is (not upgrading)
    assert params.get("HondaEpsAngleRateLimit") == (135 if upgrading else 170)
    assert not Path(params.get_param_path("HondaEpsFirmwareDriveConfig")).exists()
    assert not Path(params.get_param_path("NavigationModelDrivingEnabled")).exists()
    if upgrading:
      assert {key: params.get(key) for key in saved} == saved
      assert load_gas_learners(params, True) == experimental
    set_drive_phase(params, True)
    assert requested_configuration(params, "mici", lambda: False) == (False, False)
    assert params.get(SESSION)["effective"] is None
    set_drive_phase(params, False)
    assert params.get(SESSION) is None


@pytest.mark.parametrize("ref", ["big-nav-v2", "big-nav-v2-map-fp32"])
def test_obsolete_selection_cannot_be_restored(tmp_path, ref):
  params = Params(str(tmp_path / "params"))
  for key in ("ModelManager_ActiveBundle", "ModelManager_ActiveBundleChestnut", "ModelManager_SelectionRequest",
              "ModelManager_SelectionState"):
    params.put(key, {"ref": ref}, block=True)
  boot(params)
  boot(params)
  for key in ("ModelManager_ActiveBundle", "ModelManager_ActiveBundleChestnut", "ModelManager_SelectionRequest",
              "ModelManager_SelectionState", "ModelManager_DownloadRef"):
    assert not params.get(key)


def test_schema_and_processes(tmp_path):
  from openpilot.system.manager.process_config import managed_processes
  params = Params(str(tmp_path / "params"))
  assert {"mapsd", "navd"} <= managed_processes.keys()
  assert not any("bigv2" in name.lower() or "ptm" in name.lower() for name in managed_processes)
  assert not any(key.startswith((b"HondaEpsFirmware", b"NavigationModel")) for key in params.all_keys())
  assert "navModelStateSP" not in log.Event.schema.fields
  assert log.Event.schema.fields["gpsLocationSP"].proto.ordinal.explicit == 136


@pytest.mark.parametrize("runner", ["stock", "tinygrad"])
def test_route_changes_do_not_switch_model_process(tmp_path, monkeypatch, runner):
  from openpilot.cereal import custom
  from openpilot.sunnypilot.models import helpers
  from openpilot.sunnypilot.models.tests.bundles import installed_bundle
  from openpilot.system.athena import athenad
  from openpilot.system.manager.process_config import managed_processes
  params = Params(str(tmp_path / "params"))
  monkeypatch.setattr(athenad, "Params", lambda: params)
  monkeypatch.setattr(helpers, "chestnut_present", lambda: False)
  monkeypatch.setattr(helpers.Paths, "model_root", lambda: str(tmp_path))
  if runner == "tinygrad":
    params.put("ModelManager_ActiveBundle", installed_bundle(tmp_path, "small"), block=True)
  params.put("ModelRunnerTypeCache", int(getattr(custom.ModelManagerSP.Runner, runner)), block=True)
  params.put_bool("NavigationEnabled", True, block=True)
  targets = ("mapsd", "navd", "modeld", "modeld_tinygrad", "modeld_warmup")

  def selected(started):
    return {name for name in targets if managed_processes[name].should_run(started, params, None)}

  for destination in (None, (20, 20), (21, 20), None):
    if destination:
      athenad.dispatcher["setNavDestination"](*destination)
    else:
      athenad.dispatcher["clearNavDestination"]()
    assert selected(True) == {"navd", "mapsd", "modeld" if runner == "stock" else "modeld_tinygrad"}
  assert selected(False) == {"modeld_warmup"}
