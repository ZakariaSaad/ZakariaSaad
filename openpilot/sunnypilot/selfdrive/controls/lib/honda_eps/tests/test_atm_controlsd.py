import math

import pytest

from opendbc.car.honda.interface import CarInterface
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.car.helpers import convert_to_capnp
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.sunnypilot.selfdrive.car import interfaces
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps.tests.helpers import seed_control_state


@pytest.mark.parametrize("angle_mode, controller_type", [(True, LatControlAngle), (False, LatControlPID)])
def test_atm_controls_use_startup_selection(car_factory, tmp_path, monkeypatch, angle_mode, controller_type):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path / "params"))
  monkeypatch.setenv("LOG_ROOT", str(tmp_path / "logs"))
  with OpenpilotPrefix():
    params = Params()
    params.put_bool("HondaMepsAngleMode", angle_mode, block=True)
    params.put_bool("EnforceTorqueControl", True, block=True)
    params.put_bool("NeuralNetworkLateralControl", True, block=True)
    params.put("TorqueControlTune", 0.0, block=True)
    cp, cp_sp = car_factory(versions=(b"39990+TXM+A040\0\0",), native_sp=False)
    setup_interfaces(CarInterface, cp, cp_sp, interfaces.initialize_params(params))
    ci = CarInterface(cp, cp_sp)
    interfaces.setup_interfaces(ci, params)
    params.put("CarParams", cp.to_bytes(), block=True)
    params.put("CarParamsSP", convert_to_capnp(cp_sp).to_bytes(), block=True)

    # An edit after card publishes CarParams applies on the next car start.
    params.put_bool("HondaMepsAngleMode", not angle_mode, block=True)
    controls = Controls()
    assert type(controls.LaC) is controller_type
    assert params.get_bool("EnforceTorqueControl") and params.get_bool("NeuralNetworkLateralControl")
    seed_control_state(controls)
    controls.sm.alive['modelV2'] = True
    for _ in range(25):
      command, lateral_log = controls.state_control()
    assert command.latActive and lateral_log.active
    assert abs(command.actuators.curvature) > 0
    vm_angle = math.degrees(controls.VM.get_steer_from_curvature(-command.actuators.curvature, controls.sm["carState"].vEgo, 0.))
    assert command.actuators.steeringAngleDeg == pytest.approx(vm_angle)
    assert (command.actuators.torque == 0.) == angle_mode
    controls.sm.alive['modelV2'] = False
    command, lateral_log = controls.state_control()
    assert not command.latActive and not lateral_log.active


@pytest.mark.parametrize("should_stop", [False, True])
def test_insight_first_tick_after_launch(car_factory, tmp_path, monkeypatch, should_stop):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path / "params"))
  monkeypatch.setenv("LOG_ROOT", str(tmp_path / "logs"))
  with OpenpilotPrefix():
    params = Params()
    cp, cp_sp = car_factory(alpha_long=True, native_sp=False)
    setup_interfaces(CarInterface, cp, cp_sp, interfaces.initialize_params(params))
    params.put("CarParams", cp.to_bytes(), block=True)
    params.put("CarParamsSP", convert_to_capnp(cp_sp).to_bytes(), block=True)
    controls = Controls()
    seed_control_state(controls)
    cs = controls.sm["carState"].as_builder()
    cs.vEgo = 0.2
    plan = controls.sm["longitudinalPlan"].as_builder()

    def tick(stop, target):
      cs.aEgo = target  # Zero tracking error keeps the coasting and stopping requests identical.
      controls.sm.data["carState"] = cs.as_reader()
      plan.shouldStop, plan.aTarget = stop, target
      controls.sm.data["longitudinalPlan"] = plan.as_reader()
      command, _ = controls.state_control()
      assert command.longActive
      return command.actuators

    tick(True, -0.5)
    for _ in range(6):
      assert tick(False, 0.319).accel == pytest.approx(0.319)
    # A sender on this tick must distinguish a renewed stop from ordinary PID coasting.
    first = tick(should_stop, -0.01)
    assert first.accel == pytest.approx(-0.01)
    assert first.longControlState == ("stopping" if should_stop else "pid")
