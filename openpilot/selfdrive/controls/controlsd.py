#!/usr/bin/env python3
import math
import time
from numbers import Number

from openpilot.cereal import log
from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, DT_CTRL, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog

from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import insight_atm_image
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.selfdrive.controls.lib import honda_angle_timing
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle, STEER_ANGLE_SATURATION_THRESHOLD
from openpilot.selfdrive.controls.lib.latcontrol_curvature import LatControlCurvature
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS
from openpilot.selfdrive.locationd.helpers import PoseCalibrator, Pose
from openpilot.selfdrive.locationd.pitch_offset import (PitchOffsetLearner, SAVE_PERIOD as PITCH_OFFSET_SAVE_PERIOD,
                                                         load_pitch_offset, save_pitch_offset)

from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps.latcontrol_fw import LatControlFirmware
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps.geometry import curvature_from_angle
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps.timing import prediction_delay
from openpilot.sunnypilot.selfdrive.controls.lib.honda_eps.atm_settings import selected as insight_atm_selected

State = log.SelfdriveState.OpenpilotState
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

GPS_SERVICES = ['gpsLocationExternal', 'gpsLocation']

ACTUATOR_FIELDS = tuple(car.CarControl.Actuators.schema.fields.keys())


class Controls(ControlsExt):
  def __init__(self) -> None:
    self.params = Params()
    cloudlog.info("controlsd is waiting for CarParams")
    self.CP = messaging.log_from_bytes(self.params.get("CarParams", block=True), car.CarParams)
    cloudlog.info("controlsd got CarParams")

    # Initialize sunnypilot controlsd extension and base model state
    ControlsExt.__init__(self, self.CP, self.params)

    self.CI = interfaces[self.CP.carFingerprint](self.CP, self.CP_SP)

    self.sm = messaging.SubMaster(['lateralDelay', 'vehicleParameters', 'lateralTorqueParameters', 'modelV2', 'selfdriveState',
                                   'extrinsicsCalibration', 'deviceMotion', 'longitudinalPlan', 'lateralManeuverPlan', 'carState', 'carOutput',
                                   'driverMonitoringState', 'onroadEvents', 'driverAssistance',
                                   'gpsLocationExternal', 'gpsLocation'] + self.sm_services_ext,
                                  poll='selfdriveState',
                                  # GNSS only feeds the pitch offset learner: missing or slow GPS must never alert or block engagement
                                  ignore_alive=GPS_SERVICES, ignore_avg_freq=GPS_SERVICES, ignore_valid=GPS_SERVICES)
    self.pm = messaging.PubMaster(['carControl', 'controlsState'] + self.pm_services_ext)

    self.steer_limited_by_safety = False
    self.curvature = 0.0
    self.desired_curvature = 0.0

    self.pose_calibrator = PoseCalibrator()
    self.calibrated_pose: Pose | None = None
    # Learns the slow accelerometer pitch bias against the GNSS altitude slope; applied only to CC.orientationNED
    self.pitch_offset_learner = PitchOffsetLearner(load_pitch_offset(self.params))
    self.pitch_offset_last_save = time.monotonic()
    self.pitch_offset_last_saved = self.pitch_offset_learner.offset

    self.LoC = LongControl(self.CP, self.CP_SP)
    self.VM = VehicleModel(self.CP)
    self.insight_atm_image = insight_atm_image(self.CP.carFingerprint, self.CP.carFw)
    self.lat_smooth_seconds = honda_angle_timing.LAT_SMOOTH_SECONDS if insight_atm_selected(self.CP) else LAT_SMOOTH_SECONDS
    # Select the latched custom law before constructing any ordinary torque/NNLC
    # controller. Inactive ordinary settings and model files cannot block it.
    firmware_lac = ControlsExt.initialize_firmware_lateral_control(self, self.CI, DT_CTRL)
    self.LaC: LatControl
    if firmware_lac is not None:
      self.LaC = firmware_lac
    else:
      if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
        self.LaC = LatControlAngle(self.CP, self.CP_SP, self.CI, DT_CTRL)
      elif self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
        self.LaC = LatControlCurvature(self.CP, self.CP_SP, self.CI, DT_CTRL)
      elif self.CP.lateralTuning.which() == 'pid':
        self.LaC = LatControlPID(self.CP, self.CP_SP, self.CI, DT_CTRL)
      elif self.CP.lateralTuning.which() == 'torque':
        self.LaC = LatControlTorque(self.CP, self.CP_SP, self.CI, DT_CTRL)

      self.LaC = ControlsExt.initialize_lateral_control(self, self.LaC, self.CI, DT_CTRL)

  def update(self):
    self.sm.update(15)
    if self.sm.updated["extrinsicsCalibration"]:
      self.pose_calibrator.feed_extrinsics_calibration(self.sm['extrinsicsCalibration'])
    if self.sm.updated["deviceMotion"]:
      device_motion = Pose.from_device_motion(self.sm['deviceMotion'])
      self.calibrated_pose = self.pose_calibrator.build_calibrated_pose(device_motion)
    self.update_pitch_offset()

  def update_pitch_offset(self):
    # external receiver (10 Hz) when it is alive, otherwise the internal one (1 Hz); never both
    gps_service = 'gpsLocationExternal' if self.sm.alive['gpsLocationExternal'] else 'gpsLocation'
    if self.calibrated_pose is not None and self.sm.updated[gps_service]:
      gps = self.sm[gps_service]
      self.pitch_offset_learner.update(self.sm.logMonoTime[gps_service] * 1e-9, float(self.calibrated_pose.orientation.xyz[1]),
                                       float(self.sm['carState'].vEgo), bool(self.sm.valid[gps_service] and gps.hasFix),
                                       float(gps.altitude), float(gps.verticalAccuracy))
    self.save_pitch_offset()

  def save_pitch_offset(self, force=False):
    now = time.monotonic()
    offset = self.pitch_offset_learner.offset
    if offset != self.pitch_offset_last_saved and (force or now - self.pitch_offset_last_save >= PITCH_OFFSET_SAVE_PERIOD):
      save_pitch_offset(self.params, offset)
      self.pitch_offset_last_save, self.pitch_offset_last_saved = now, offset

  def state_control(self):
    CS = self.sm['carState']

    # Update VehicleModel
    lp = self.sm['vehicleParameters']
    x = max(lp.stiffnessFactor, 0.1)
    sr = max(lp.steerRatio, 0.1)
    self.VM.update_params(x, sr)

    steer_angle_without_offset = math.radians(CS.steeringAngleDeg - lp.angleOffsetDeg)
    self.curvature = -self.VM.calc_curvature(steer_angle_without_offset, CS.vEgo, lp.roll)
    if isinstance(self.LaC, LatControlFirmware) and self.LaC.geometry_mode == "james":
      # Keep engagement/current-curvature feedback in the selected local rack
      # geometry, without changing the shared VehicleModel or live parameters.
      self.curvature = curvature_from_angle(self.VM, CS.vEgo, lp.roll,
                                            CS.steeringAngleDeg - lp.angleOffsetDeg, "james")

    # Update Torque Params
    if self.CP.lateralTuning.which() == 'torque' and not isinstance(self.LaC, LatControlFirmware):
      torque_params = self.sm['lateralTorqueParameters']
      if self.sm.all_checks(['lateralTorqueParameters']) and torque_params.useParams:
        self.LaC.update_torque_parameters(torque_params.latAccelFactorFiltered, torque_params.latAccelOffsetFiltered,
                                           torque_params.frictionCoefficientFiltered)

        self.LaC.extension.update_limits()

      self.LaC.extension.update_model_v2(self.sm['modelV2'])

      self.LaC.extension.update_lateral_lag(self.lat_delay)

    long_plan = self.sm['longitudinalPlan']
    model_v2 = self.sm['modelV2']

    CC = car.CarControl.new_message()
    CC.enabled = self.sm['selfdriveState'].enabled

    # Check which actuators can be enabled
    standstill = abs(CS.vEgo) <= max(self.CP.minSteerSpeed, 0.3) or CS.standstill

    # Get which state to use for active lateral control
    _lat_active = self.get_lat_active(self.sm)

    CC.latActive = _lat_active and not CS.steerFaultTemporary and not CS.steerFaultPermanent and \
                   (not standstill or self.CP.steerAtStandstill)
    if self.insight_atm_image and not self.sm.alive['modelV2']:
      CC.latActive = False
    CC.longActive = CC.enabled and not any(e.overrideLongitudinal for e in self.sm['onroadEvents']) and \
                    (self.CP.openpilotLongitudinalControl or not self.CP_SP.pcmCruiseSpeed)

    actuators = CC.actuators
    actuators.longControlState = self.LoC.long_control_state

    # Enable blinkers while lane changing
    if model_v2.meta.laneChangeState != LaneChangeState.off:
      CC.leftBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.left
      CC.rightBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.right

    if not CC.latActive:
      self.LaC.reset()
      self.lane_centering.reset()
    if not CC.longActive:
      self.LoC.reset()

    # accel PID loop
    pid_accel_limits = self.CI.get_pid_accel_limits(self.CP, self.CP_SP, CS.vEgo, CS.vCruise * CV.KPH_TO_MS)
    actuators.accel = float(self.LoC.update(CC.longActive, CS, long_plan.aTarget, long_plan.shouldStop, pid_accel_limits))

    # Steering PID loop and lateral MPC
    # Reset desired curvature to current to avoid violating the limits on engage
    if self.sm.valid['lateralManeuverPlan']:
      new_desired_curvature = self.sm['lateralManeuverPlan'].desiredCurvature if CC.latActive else self.curvature
    else:
      new_desired_curvature = model_v2.action.desiredCurvature if CC.latActive else self.curvature

    new_desired_curvature = self.lane_centering.update(
      new_desired_curvature, model_v2, CS.vEgo,
      self.lane_centering_enabled,
      self.lane_center_offset,
      self.lane_centering_e2e_authority,
      CC.latActive,
      bool(self.sm.all_checks(['modelV2'])),
      self.lane_centering_pause_on_signal,
      bool(CS.leftBlinker or CS.rightBlinker))

    self.desired_curvature, curvature_limited = clip_curvature(CS.vEgo, self.desired_curvature, new_desired_curvature, lp.roll)
    lat_delay = self.sm["lateralDelay"].lateralDelay + self.lat_smooth_seconds
    if isinstance(self.LaC, LatControlFirmware):
      lat_delay = prediction_delay(CS.vEgo) + LAT_SMOOTH_SECONDS

    actuators.curvature = self.desired_curvature
    steer, lateral_output, lac_log = self.LaC.update(CC.latActive, CS, self.VM, lp,
                                                     self.steer_limited_by_safety, self.desired_curvature,
                                                     self.calibrated_pose, curvature_limited, lat_delay)
    if isinstance(self.LaC, LatControlFirmware) and self.LaC.driver_override_active:
      # The firmware controller retains its override history while the driver
      # holds the wheel, but the transmitted LKAS request must be off.
      CC.latActive = False
    actuators.torque = float(steer)
    if self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      actuators.curvature = float(lateral_output)
    else:
      actuators.steeringAngleDeg = float(lateral_output)
    # Ensure no NaNs/Infs
    for p in ACTUATOR_FIELDS:
      attr = getattr(actuators, p)
      if not isinstance(attr, Number):
        continue

      if not math.isfinite(attr):
        cloudlog.error(f"actuators.{p} not finite {actuators.to_dict()}")
        setattr(actuators, p, 0.0)

    return CC, lac_log

  def publish(self, CC, lac_log):
    CS = self.sm['carState']

    # Orientation and angle rates can be useful for carcontroller
    # Only calibrated (car) frame is relevant for the carcontroller
    CC.currentCurvature = self.curvature
    if self.calibrated_pose is not None:
      orientation_ned = self.calibrated_pose.orientation.xyz.tolist()
      orientation_ned[1] -= self.pitch_offset_learner.offset  # roll and yaw untouched
      CC.orientationNED = orientation_ned
      CC.angularVelocity = self.calibrated_pose.angular_velocity.xyz.tolist()

    CC.cruiseControl.override = CC.enabled and not CC.longActive and (self.CP.openpilotLongitudinalControl or not self.CP_SP.pcmCruiseSpeed)
    CC.cruiseControl.cancel = CS.cruiseState.enabled and (not CC.enabled or not self.CP.pcmCruise)
    CC.cruiseControl.resume = CC.enabled and CS.cruiseState.standstill and not self.sm['longitudinalPlan'].shouldStop

    hudControl = CC.hudControl
    hudControl.setSpeed = float(CS.vCruiseCluster * CV.KPH_TO_MS)
    hudControl.speedVisible = CC.enabled
    hudControl.lanesVisible = CC.enabled
    hudControl.leadVisible = self.sm['longitudinalPlan'].hasLead
    hudControl.leadDistanceBars = self.sm['selfdriveState'].personality.raw + 1
    hudControl.visualAlert = self.sm['selfdriveState'].alertHudVisual

    hudControl.rightLaneVisible = True
    hudControl.leftLaneVisible = True
    if self.sm.valid['driverAssistance']:
      hudControl.leftLaneDepart = self.sm['driverAssistance'].leftLaneDeparture
      hudControl.rightLaneDepart = self.sm['driverAssistance'].rightLaneDeparture

    if self.get_lat_active(self.sm):
      CO = self.sm['carOutput']
      if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
        self.steer_limited_by_safety = abs(CC.actuators.steeringAngleDeg - CO.actuatorsOutput.steeringAngleDeg) > \
                                              STEER_ANGLE_SATURATION_THRESHOLD
      else:
        limit_threshold = 1e-2 * self.LaC.output_scale if isinstance(self.LaC, LatControlFirmware) else 1e-2
        self.steer_limited_by_safety = abs(CC.actuators.torque - CO.actuatorsOutput.torque) > limit_threshold

    # TODO: both controlsState and carControl valids should be set by
    #       sm.all_checks(), but this creates a circular dependency

    # controlsState
    dat = messaging.new_message('controlsState')
    dat.valid = CS.canValid
    cs = dat.controlsState

    cs.curvature = self.curvature
    cs.longitudinalPlanMonoTime = self.sm.logMonoTime['longitudinalPlan']
    cs.lateralPlanMonoTime = self.sm.logMonoTime['modelV2']
    cs.desiredCurvature = self.desired_curvature
    cs.longControlState = self.LoC.long_control_state
    cs.upAccelCmd = float(self.LoC.pid.p)
    cs.uiAccelCmd = float(self.LoC.pid.i)
    cs.ufAccelCmd = float(self.LoC.pid.f)
    cs.forceDecel = bool(self.sm['driverMonitoringState'].noResponseForceDecel or
                         (self.sm['selfdriveState'].state == State.softDisabling))

    # trigger the car's stock driver monitoring escalation
    CC.driverMonitoringEscalation = cs.forceDecel

    lat_tuning = self.CP.lateralTuning.which()
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      cs.lateralControlState.angleState = lac_log
    elif self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      cs.lateralControlState.curvatureState = lac_log
    elif isinstance(self.LaC, LatControlFirmware) or lat_tuning == 'pid':
      cs.lateralControlState.pidState = lac_log
    elif lat_tuning == 'torque':
      cs.lateralControlState.torqueState = lac_log

    self.pm.send('controlsState', dat)

    # carControl
    cc_send = messaging.new_message('carControl')
    cc_send.valid = CS.canValid
    cc_send.carControl = CC
    self.pm.send('carControl', cc_send)

  def run(self):
    rk = Ratekeeper(100, print_delay_threshold=None)
    try:
      while True:
        self.update()
        CC, lac_log = self.state_control()
        self.publish(CC, lac_log)
        self.get_params_sp(self.sm)
        self.run_ext(self.sm, self.pm)
        rk.monitor_time()
    finally:
      self.save_pitch_offset(force=True)


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  controls = Controls()
  controls.run()


if __name__ == "__main__":
  main()
