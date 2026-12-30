from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.honda.insight_stop import classify_motion
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import INSIGHT, eps, startup
from opendbc.car.honda.values import DBC


def test_motion_alert_is_observational_and_clears_between_sends(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=True)

  def run(transition):
    ci = CarInterface(cp, sp)
    ctrl = ci.CC
    ctrl.insight_gas_offset_panda_ready = ctrl.insight_gas_offset_panda_authority = True
    packer = CANPacker(DBC[INSIGHT][Bus.pt])
    cc = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
    cc.actuators.longControlState = "pid"
    cc.actuators.accel = -.95
    try:
      results = []
      for i in range(54):
        k = i // 2
        speed = .67 - .0176 * k if k < 26 else .27
        now = 1_000_000_000 + i * 10_000_000
        word = 120 if transition and k >= 24 else -30
        frame = packer.make_can_msg("GAS_PEDAL_2", 1, {"ENGINE_TORQUE_ESTIMATE": word})
        ci.update([(now - 5_000_000, [frame])])
        state = ci.CS.out
        state.vEgo = state.vEgoRaw = speed
        state.aEgo = -.85
        ci.CS.lowspeed_source = speed * 3.6
        state.canValid, state.standstill, state.canTimeout = True, False, False
        ctrl.insight_stop_intent = classify_motion(-.95, -.95, False, False, .2)
        if i == 53:
          state.brakePressed = True
        out, sends = ci.apply(cc.as_reader(), structs.CarControlSP(), now)
        results.append((sends, out.accel, ctrl.brake_pid.i, ctrl.insight_adaptive.trim))
        if i == 52:
          assert ctrl.insight_motion_alert == transition
          data, = [buf for addr, buf, bus in sends if addr == 0x1df and bus == 1]
          assert ctrl.insight_braking and int.from_bytes(data[:2], "big", signed=True) == -30000
          assert ctrl.insight_motion.assisted == transition
          assert ctrl.insight_adaptive.trim > 0.
      assert not ctrl.insight_motion_alert and not ctrl.insight_adaptive.trim
      return results
    finally:
      ctrl.finish_gas_learning()

  assert run(False) == run(True)
