import math
import sys
import threading
import time
from collections import deque
from queue import Empty, Queue

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, Bus, DT_CTRL, rate_limit, make_tester_present_msg, structs
from opendbc.car.common.pid import PIDController
from opendbc.car.carlog import carlog
from opendbc.car.honda import hondacan
from opendbc.car.honda.insight_adaptive import AdaptiveBrake
from opendbc.car.honda.insight_easing import BrakeEasing
from opendbc.car.honda.insight_handoff import BrakeHandoff
from opendbc.car.honda.insight_hold import HoldTransition
from opendbc.car.honda.insight_motion import MotionQuality
from opendbc.car.honda.insight_response import Response
from opendbc.car.honda.insight_stop import MAX_SPEED, StopResponse
from opendbc.car.honda.angle_profiles import angle_profile
from opendbc.car.honda.honda_meps_angle_mode import ENGAGE_FADE_S, AngleModeSender, angle_mode
from opendbc.car.honda.meps.protocol import V3_DRIVE, V3_STANDBY
from opendbc.car.honda.modified_eps import below_min_steer_speed, current_settings
from opendbc.car.honda.values import insight_atm_image, insight_gas_offset_enabled
from opendbc.car.honda.nidec_long_helpers import InsightCoastLog, governing_set_speed, nidec_set_speed_governed, update_insight_braking
from opendbc.car.honda.values import CAR, CruiseButtons, HondaFlags, CarControllerParams
from opendbc.car.interfaces import CarControllerBase

from opendbc.sunnypilot.car.honda.mads import MadsCarController
from opendbc.sunnypilot.car.honda.gas_interceptor import GasInterceptorCarController
from opendbc.sunnypilot.car.honda.icbm import IntelligentCruiseButtonManagementInterface
from opendbc.sunnypilot.car.honda.eps_mod import EpsModCarController

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState


def compute_gb_honda_bosch(accel, speed):
  # TODO returns 0s, is unused
  return 0.0, 0.0


def compute_gb_honda_nidec(accel, speed):
  creep_brake = 0.0
  creep_speed = 2.3
  creep_brake_value = 0.15
  if speed < creep_speed:
    creep_brake = (creep_speed - speed) / creep_speed * creep_brake_value
  gb = float(accel) / 4.8 - creep_brake
  return np.clip(gb, 0.0, 1.0), np.clip(-gb, 0.0, 1.0)


def compute_gas_brake(accel, speed, CP):
  if CP.flags & HondaFlags.BOSCH:
    return compute_gb_honda_bosch(accel, speed)
  else:
    return compute_gb_honda_nidec(accel, speed)


# TODO not clear this does anything useful
def actuator_hysteresis(brake, braking, brake_steady):
  # hyst params
  brake_hyst_on = 0.02    # to activate brakes exceed this value
  brake_hyst_off = 0.005  # to deactivate brakes below this value
  brake_hyst_gap = 0.01   # don't change brake command for small oscillations within this value

  # *** hysteresis logic to avoid brake blinking. go above 0.1 to trigger
  if (brake < brake_hyst_on and not braking) or brake < brake_hyst_off:
    brake = 0.
  braking = brake > 0.

  # for small brake oscillations within brake_hyst_gap, don't change the brake command
  if brake == 0.:
    brake_steady = 0.
  elif brake > brake_steady + brake_hyst_gap:
    brake_steady = brake - brake_hyst_gap
  elif brake < brake_steady - brake_hyst_gap:
    brake_steady = brake + brake_hyst_gap
  brake = brake_steady

  return brake, braking, brake_steady


def brake_pump_hysteresis(apply_brake, apply_brake_last, last_pump_ts, ts):
  pump_on = False

  # reset pump timer if:
  # - there is an increment in brake request
  # - we are applying steady state brakes and we haven't been running the pump
  #   for more than 20s (to prevent pressure bleeding)
  if apply_brake > apply_brake_last or (ts - last_pump_ts > 20. and apply_brake > 0):
    last_pump_ts = ts

  # once the pump is on, run it for at least 0.2s
  if ts - last_pump_ts < 0.2 and apply_brake > 0:
    pump_on = True

  return pump_on, last_pump_ts


def process_hud_alert(hud_alert):
  alert_fcw = False
  alert_steer_required = False

  # Make sure FCW is prioritized over steering required
  # TODO: implement separate available LDW alert
  if hud_alert == VisualAlert.fcw:
    alert_fcw = True
  elif hud_alert in (VisualAlert.steerRequired, VisualAlert.ldw):
    alert_steer_required = True

  return alert_fcw, alert_steer_required


GAS_LEARNER_DEFAULTS = {"HondaGasFactorParams": 1.0, "HondaGasAlphaParams": 0.0, "HondaWindFactorParams": 1.0}
INSIGHT_GAS_LEARNERS = "HondaInsightGasOffsetLearners"
# Insight-only wind learner: slower per-tick step (was 1000) and a tight clip (was 0.1..3.0, shared with other Bosch cars)
INSIGHT_WIND_LEARN_SPEED = 3000
INSIGHT_WIND_BOUNDS = (0.5, 1.5)


class InsightGasAlphaLearner:
  # ACC_CONTROL is sent every other control frame. Require 100 ms of stable
  # near-coast demand, plus clean control history through the response delay.
  STABLE_SAMPLES = 6
  MAX_REQUEST_SPAN = 0.1  # m/s²
  FORCE_SCALE = 1.0  # m/s²
  LEARN_SPEED = 1500.

  def __init__(self, delay):
    samples = delay / (2 * DT_CTRL)
    self.steps = math.floor(samples)
    self.fraction = samples - self.steps
    self.requests = deque(maxlen=max(self.STABLE_SAMPLES, math.ceil(samples) + 1))
    self.in_band = 0
    self.last_frame = -3

  def update(self, frame, alpha, request, measured, force, valid, limited, gas_word, at_set_speed):
    eligible = valid and not limited and gas_word is not None
    if not eligible or frame != self.last_frame + 2:
      self.requests.clear()
      self.in_band = 0
    if not eligible:
      return alpha

    self.last_frame = frame
    self.requests.append(request)
    self.in_band = self.in_band + 1 if -0.5 < force - alpha < 0.1 else 0
    if self.in_band < self.STABLE_SAMPLES or len(self.requests) < self.requests.maxlen:
      return alpha

    recent = list(self.requests)[-self.STABLE_SAMPLES:]
    lo, hi = min(recent), max(recent)
    if hi - lo > self.MAX_REQUEST_SPAN or lo <= measured <= hi:
      return alpha

    # 250 ms falls between sends 12 and 13. Require agreement on direction,
    # retaining the existing feedback magnitude only for corroborated errors.
    delayed = self.requests[-1 - self.steps]
    if self.fraction:
      delayed += self.fraction * (self.requests[-2 - self.steps] - delayed)
    error = request - measured
    if error * (delayed - measured) <= 0. or (at_set_speed and gas_word > 0 and error > 0.):
      return alpha

    # The multiplier update is proportional to force and acts on force again.
    # Give the bias less weight where the multiplier has more influence.
    weight = max(0., 1. - (max(0., force) / self.FORCE_SCALE) ** 2)
    correction = min(1., max(-1., weight * error)) / self.LEARN_SPEED
    return float(min(0.4, max(0., alpha + correction)))


class InsightGasFactorLearner:
  # Use the same stability window as bias learning, but only on actual
  # positive propulsion. Signed coasting is never a gain observation.
  LEARN_SPEED = 150.
  MIN_FACTOR, MAX_FACTOR = .1, 3.

  def __init__(self, delay):
    samples = delay / (2 * DT_CTRL)
    self.steps = math.floor(samples)
    self.fraction = samples - self.steps
    self.history = deque(maxlen=max(InsightGasAlphaLearner.STABLE_SAMPLES, math.ceil(samples) + 1))
    self.last_frame = -3
    self.before_max = None

  def reset(self):
    self.history.clear()
    self.before_max = None

  def delayed(self, index):
    value = self.history[-1 - self.steps][index]
    if self.fraction:
      value += self.fraction * (self.history[-2 - self.steps][index] - value)
    return value

  def update(self, frame, factor, request, measured, force, valid, limited, gas_word):
    if frame != self.last_frame + 2:
      self.reset()
    self.last_frame = frame
    if not valid or limited or gas_word is None or gas_word <= 0 or force <= 0.:
      self.reset()
      return factor

    # At high demand never increase beyond the last unsaturated factor.
    if self.before_max is None or force < CarControllerParams.BOSCH_ACCEL_MAX:
      self.before_max = factor
    self.history.append((request, force))
    if len(self.history) < self.history.maxlen:
      return factor

    recent = [p[0] for p in list(self.history)[-InsightGasAlphaLearner.STABLE_SAMPLES:]]
    lo, hi = min(recent), max(recent)
    if hi - lo > InsightGasAlphaLearner.MAX_REQUEST_SPAN or lo <= measured <= hi:
      return factor

    # Attribute acceleration only to the part of the error corroborated
    # by both requests. Bound sensitivity by the smaller demand and the
    # effort actually sent through the linear, unrestricted lookup.
    current = request - measured
    delayed = self.delayed(0) - measured
    if current * delayed <= 0.:
      return factor
    error = min(current, delayed, key=abs)
    effort = min(force, self.delayed(1), factor * force)
    updated = min(self.MAX_FACTOR, max(self.MIN_FACTOR, factor + error * effort / self.LEARN_SPEED))
    if force >= CarControllerParams.BOSCH_ACCEL_MAX:
      return min(self.before_max, updated)
    self.before_max = updated
    return updated


def validated_gas_factor(value):
  if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
    return GAS_LEARNER_DEFAULTS["HondaGasFactorParams"]
  return min(InsightGasFactorLearner.MAX_FACTOR, max(InsightGasFactorLearner.MIN_FACTOR, float(value)))


def load_gas_learners(params, offset):
  if offset:
    profile = params.get(INSIGHT_GAS_LEARNERS)
    values = GAS_LEARNER_DEFAULTS.copy()
    if profile is None:
      # First use starts at the original Insight defaults, independently of the normal tune.
      params.put(INSIGHT_GAS_LEARNERS, values, block=True)
    elif isinstance(profile, dict):
      for key in values:
        value = profile.get(key)
        if type(value) in (int, float) and abs(value) <= sys.float_info.max:
          values[key] = float(value)
    return values

  values = {}
  for key, default in GAS_LEARNER_DEFAULTS.items():
    value = params.get(key)
    values[key] = default if value is None else value
  return values


class HondaParamWriter:
  # Pace disk writes and skip unchanged values.
  PARAM_WRITE_SPACING = 1.0  # s

  def __init__(self, params):
    self._params = params
    self._queue = Queue()
    self._written = {}
    self._final_keys = set()
    self._lock = threading.Lock()
    self._thread = threading.Thread(target=self._run, name="honda-param-writer", daemon=True)
    self._thread.start()

  def put_many(self, values):
    self._queue.put({key: value.copy() if isinstance(value, dict) else float(value) for key, value in values.items()})

  def _write(self, key, value):
    if key not in self._final_keys and self._written.get(key) != value:
      self._params.put(key, value, block=True)
      self._written[key] = value
      return True
    return False

  def finish(self, values):
    # Serialize with an in-flight disk write, then retire just these keys. Older items
    # in the queue or worker's private pending map cannot overwrite the final snapshot.
    with self._lock:
      for key, value in values.items():
        self._write(key, value)
        self._final_keys.add(key)

  def _drain(self, pending, block):
    # Collapse queued snapshots so delayed writes keep only the newest value per key.
    try:
      if block:
        pending.update(self._queue.get())
      while True:
        pending.update(self._queue.get_nowait())
    except Empty:
      pass

  def _run(self):
    pending = {}
    while True:
      self._drain(pending, block=not pending)

      key, value = next(iter(pending.items()))
      del pending[key]
      # block=True keeps the pacing on the disk op itself rather than on a handoff to the
      # C++ async queue, which would re-create the burst
      # a key that is not registered in this openpilot build must not take the writer thread
      # down with it (every other learned value would silently stop persisting)
      try:
        with self._lock:
          if not self._write(key, value):
            continue
      except Exception:
        pass
      time.sleep(self.PARAM_WRITE_SPACING)


class CarController(CarControllerBase, MadsCarController, GasInterceptorCarController, IntelligentCruiseButtonManagementInterface,
                    EpsModCarController):
  def __init__(self, dbc_names, CP, CP_SP):
    CarControllerBase.__init__(self, dbc_names, CP, CP_SP)
    MadsCarController.__init__(self)
    GasInterceptorCarController.__init__(self, CP, CP_SP)
    IntelligentCruiseButtonManagementInterface.__init__(self, CP, CP_SP)
    EpsModCarController.__init__(self, CP, CP_SP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.params = CarControllerParams(CP)
    self.CAN = hondacan.CanBus(CP)
    self.tja_control = bool(CP.flags & HondaFlags.BOSCH_TJA_CONTROL)

    self.braking = False
    self.brake_steady = 0.
    self.brake_last = 0.
    self.apply_brake_last = 0
    self.last_pump_ts = 0.
    self.stopping_counter = 0

    self.accel = 0.0
    self.speed = 0.0
    self.gas = 0.0
    self.brake = 0.0
    self.last_torque = 0.0
    self.insight = CP.carFingerprint == CAR.HONDA_INSIGHT
    self.angle_sender = None
    self.atm_image = insight_atm_image(CP.carFingerprint, CP.carFw)
    if self.insight:
      from openpilot.common.params import Params
      self.insight_gas_offset = insight_gas_offset_enabled(CP)
      self.insight_gas_offset_panda_ready = False
      self.insight_gas_offset_panda_authority = False
      self.angle_sender = AngleModeSender(angle_profile(CP)) if angle_mode(CP) else None
      self.modified_eps_settings = None
      self.apply_angle_raw = 0
      self.param_writer = HondaParamWriter(Params())
      self.insight_last_propulsion_frame = -3
      self.insight_propulsion_start = 0
      self.response = Response()
      self.insight_stop_intent = None
      self.stop_response = StopResponse()
      self.insight_hold = HoldTransition()
      self.insight_motion = MotionQuality()
      self.insight_motion_log_frame = -100
      self.insight_motion_alert = False
      self.brake_handoff = BrakeHandoff()
      self.insight_adaptive = AdaptiveBrake()
      self.insight_easing = BrakeEasing()
      self.insight_creep_target = 0.
      self.insight_braking = False  # Insight brake request hysteresis state
      self.insight_coast_log = InsightCoastLog()  # logged only
      self.insight_coast_parts = (0.0, 0.0, 0.0, 0.0)
      self.bosch_last_gas = 0
      self.override_reduction = 0.
      self.last_applied_brake = 0.0
      gas_learners = load_gas_learners(Params(), self.insight_gas_offset)
      self.alpha_learner = InsightGasAlphaLearner(CP.longitudinalActuatorDelay)
      self.gasalpha = gas_learners["HondaGasAlphaParams"]
      self.gasfactor = validated_gas_factor(gas_learners["HondaGasFactorParams"])
      self.factor_learner = InsightGasFactorLearner(CP.longitudinalActuatorDelay)
      self.windfactor = gas_learners["HondaWindFactorParams"]
      self.pitch = 0.0
      # Bosch extra-brake controller
      self.brake_pid = PIDController(k_p=0.0,
                                     k_i=1.0,
                                     pos_limit=0.0,
                                     neg_limit=-2.0,
                                     rate=50)
      self.brake_pid.reset()

  def _gas_learner_snapshot(self):
    values = {"HondaGasFactorParams": float(self.gasfactor), "HondaGasAlphaParams": float(self.gasalpha),
              "HondaWindFactorParams": float(self.windfactor)}
    return {INSIGHT_GAS_LEARNERS: values} if self.insight_gas_offset else values

  def finish_gas_learning(self):
    if self.CP.carFingerprint == CAR.HONDA_INSIGHT and self.CP.openpilotLongitudinalControl:
      self.param_writer.finish(self._gas_learner_snapshot())

  def _learn_insight_wind(self, CC, state, commands, use_offset, force, drag, governed):
    # Driver brakePressed alone misses automatic braking. Inspect the final
    # signed gas word: the offset can turn a positive pedal demand into coast.
    if (not CC.enabled or not CC.longActive or CC.actuators.longControlState != LongCtrlState.pid
        or self.insight_braking or not state.canValid or state.standstill
        or state.gasPressed or state.brakePressed or state.stockAeb or state.brakeHoldActive or state.parkingBrake
        or not math.isfinite(state.vEgo) or state.vEgo <= 0. or not math.isfinite(state.aEgo)
        or len(CC.orientationNED) != 3 or not math.isfinite(CC.orientationNED[1])
        or (self.insight_gas_offset and not use_offset) or force <= 0.):
      return
    if not any(addr == 0x1DF and int.from_bytes(data[:2], "big", signed=True) > 0 for addr, data, _ in commands):
      return
    # ACC packets are emitted every other controller frame. A missing, invalid,
    # braking or signed coast packet breaks the run, including a skipped send.
    if self.frame != self.insight_last_propulsion_frame + 2:
      self.insight_propulsion_start = self.frame
    self.insight_last_propulsion_frame = self.frame
    if governed or (self.frame - self.insight_propulsion_start) * DT_CTRL < self.CP.longitudinalActuatorDelay:
      return
    error = CC.actuators.accel - state.aEgo
    if error == 0. or not math.isfinite(error):
      return
    # The learned gas factor can clip the wire command below the force limit.
    # Check the rounded pre-offset word so both profiles use the same ceiling.
    if error > 0. and (force >= self.params.BOSCH_ACCEL_MAX or math.floor(self.gas + .5) >= self.params.BOSCH_GAS_LOOKUP_V[-1]):
      return
    step = 1. + drag / INSIGHT_WIND_LEARN_SPEED
    self.windfactor = np.clip(self.windfactor * (step if error > 0. else 1. / step), *INSIGHT_WIND_BOUNDS)

  def _insight_control_active(self, CC, CS):
    state = CS.out
    if self.insight_gas_offset:
      if not self.insight_gas_offset_panda_ready or not hasattr(CS, "lowspeed_source"):
        return False
      # The 10 Hz permission report may trail engagement. Leave ordinary
      # braking to the existing Panda checks, but never send gas on that gap.
      if not self.insight_gas_offset_panda_authority and CC.actuators.accel > 0.:
        return False
    return (CC.enabled and CC.longActive and state.canValid and not state.gasPressed and not state.brakePressed
            and not state.stockAeb and not state.brakeHoldActive and not state.parkingBrake)

  def _insight_override(self, CC, state):
    # Run at 100 Hz. A driver intervention between two ACC sends still
    # invalidates the launch ramp and the delayed observations.
    self.gas = self.bosch_last_gas = self.accel = 0.
    self.insight_hold.output = 0.
    self.insight_last_propulsion_frame = self.alpha_learner.last_frame = -3
    self.factor_learner.reset()
    self.brake_pid.reset()
    self.insight_braking = False
    self.last_applied_brake = 0.
    self.stopping_counter = 0

    # Keep the soft handoff of a driver-assisted launch without integrating
    # a brake demand while the driver owns the pedal. This transient can
    # only reduce positive propulsion, never request braking or persist.
    healthy = (CC.enabled and state.canValid and not state.brakePressed and not state.stockAeb and
               not state.brakeHoldActive and not state.parkingBrake and not state.standstill and
               1e-3 <= state.vEgo < 3. and math.isfinite(state.aEgo) and
               (not self.insight_gas_offset or (self.insight_gas_offset_panda_ready and
                                               (state.gasPressed or self.insight_gas_offset_panda_authority))))
    # The pedal can clear on the intervening 100 Hz tick just before
    # longActive resumes. Only carry the reduction to the next ACC send.
    if not healthy or (not state.gasPressed and self.frame % 2 == 0):
      self.override_reduction = 0.
    elif self.frame % 2 == 0:
      self.override_reduction = min(2., max(0., self.override_reduction + state.aEgo * (2 * DT_CTRL)))

  def _insight_acc(self, CC, CS, accel, can_sends, active, intent=None):
    actuators = CC.actuators
    hud_control = CC.hudControl
    hill_brake = math.sin(self.pitch) * ACCELERATION_DUE_TO_GRAVITY
    set_speed = governing_set_speed(CS.out.cruiseState.speed, hud_control.setSpeed)
    set_speed_governed = nidec_set_speed_governed(CS.out.vEgo, set_speed)
    wind_brake_ms2 = np.interp(CS.out.vEgo, [0.0, 13.4, 22.4, 31.3, 40.2], [0.000, 0.049, 0.136, 0.267, 0.441]) # in m/s2 units

    if not active:
      self.insight_coast_log.update(self.frame, False, False, 0., CS.out.vEgo, set_speed, self.insight_coast_parts)
      if not self.insight_gas_offset or (self.insight_gas_offset_panda_ready and hasattr(CS, "lowspeed_source")):
        can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, False, 0., 0., 0, self.CP,
                                                      0., braking=False))
      return

    returning = (self.brake_handoff.returning and actuators.longControlState == LongCtrlState.stopping
                 and accel < 0. and self.stop_response.acquire and not self.stop_response.retain)
    if (accel < 1e-3) and math.isfinite(CS.out.aEgo) and (CS.out.vEgo < 3.0) and not (-1e-3 < CS.out.vEgo < 1e-3):
      brake_addon = self.brake_pid.update(error=accel - CS.out.aEgo, speed=CS.out.vEgo)
      targetaccel = min(accel, accel + brake_addon)
    else:
      if self.brake_pid.i < 0.0:
        held = self.stopping_counter > 0 and self.insight_braking and self.accel < 0.
        applied, self.brake_pid.i = self.brake_handoff.release(self.frame, self.brake_pid.i, accel, self.accel, self.insight_braking,
                                                               held, self.stop_response.retain, hill_brake, wind_brake_ms2 * self.windfactor,
                                                               self.gasalpha)
      else:
        self.brake_pid.reset()
        applied = 0.
      targetaccel = min(accel, accel + applied)
    if self.response_active:
      targetaccel = self.response.update(accel, targetaccel, CS.out.vEgo, CS.out.aEgo)
      targetaccel = self.insight_easing.apply(CS.out.vEgo, CS.out.vEgoRaw, targetaccel,
                                              wind_brake_ms2 * self.windfactor + hill_brake, self.insight_adaptive.trim)
    requested = targetaccel
    if actuators.longControlState == LongCtrlState.stopping:  # simulate the old stoppingDecelRate of 0.1 m/s^2/s @ 50hz
      # Ramp from zero on a renewed stop, never from the previous positive launch demand.
      targetaccel = max(targetaccel, min(self.last_applied_brake, 0.0) - 0.002)
    if targetaccel <= 0. or actuators.longControlState == LongCtrlState.stopping:
      self.override_reduction = 0.
    if self.override_reduction > 0.:
      self.override_reduction = max(0., self.override_reduction - 2 * DT_CTRL)
      # Never cross into negative pedal force on a downhill.
      available = targetaccel + wind_brake_ms2 * self.windfactor + hill_brake + self.gasalpha
      targetaccel -= max(0., min(self.override_reduction, targetaccel, available))
    self.last_applied_brake = targetaccel
    # The native ramp keeps its own memory across a temporary brake supplement.
    targetaccel = self.stop_response.apply(targetaccel, wind_brake_ms2 * self.windfactor + hill_brake + self.gasalpha, requested)
    if returning and self.accel < -.60:
      # Limit release on a canceled departure without changing the native stop ramp.
      targetaccel = min(targetaccel, self.accel + .08)
      self.stop_response.previous = min(0., targetaccel)
    targetaccel -= self.insight_adaptive.update(CS.out.vEgo, CS.out.vEgoRaw, self.pitch, targetaccel,
                                               self.response.creep_extra, self.insight_braking, self.accel,
                                               self.last_applied_brake - targetaccel)
    self.accel = float(np.clip(targetaccel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
    gas_pedal_force = targetaccel + wind_brake_ms2 * self.windfactor + hill_brake + self.gasalpha
    self.insight_coast_parts = (targetaccel, wind_brake_ms2 * self.windfactor, hill_brake, self.gasalpha)

    propulsion = not self.insight_gas_offset or self.insight_gas_offset_panda_authority
    self.gas = float(np.interp((gas_pedal_force) * self.gasfactor,
                               [0, self.params.BOSCH_GAS_LOOKUP_BP[1]], self.params.BOSCH_GAS_LOOKUP_V))

    # limit gas ramp to 60 units per frame, matches stock.  Higher sometimes causes powertrain to ignore gas command.
    max_gas = max(60, self.bosch_last_gas + 60)
    ramp_limited = self.gas > max_gas
    self.gas = min(self.gas, max_gas)

    stopping = (actuators.longControlState == LongCtrlState.stopping or self.stop_response.retain) and self.accel <= 0.0
    self.stopping_counter = self.stopping_counter + 1 if stopping else 0

    # Retain signed coasting when it already meets demand. Once braking or
    # falling short, keep learned propulsion offset out of brake selection.
    active_decel = (self.response_active and CC.longActive and not stopping and accel < 0.
                    and intent is not None and intent.slowing)
    selection_force = gas_pedal_force
    if active_decel and (self.insight_braking or CS.out.aEgo > intent.plan + .04):
      selection_force -= self.gasalpha + (.04 if self.insight_braking and targetaccel < -.06 else 0.)
    self.insight_braking = update_insight_braking(self.insight_braking, selection_force, bool(CC.longActive))
    if returning and CC.longActive and self.accel < -.001:
      self.insight_braking = True
    insight_braking = self.insight_braking
    if not propulsion or stopping or insight_braking or gas_pedal_force <= 0.:
      self.gas = 0.
    # Match CAN packing: the first positive signed word rounds up at 128.5.
    if active_decel and intent.confirmed and not insight_braking and self.gas >= 128.5:
      gas_pedal_force = 0.
      self.gas = 0.
      ramp_limited = True
    self.bosch_last_gas = self.gas
    coast_msg = self.insight_coast_log.update(self.frame, CC.longActive, insight_braking, gas_pedal_force, CS.out.vEgo,
                                              governing_set_speed(CS.out.cruiseState.speed, hud_control.setSpeed),
                                              self.insight_coast_parts)
    if coast_msg is not None:
      carlog.info(coast_msg)
    if self.frame % 26 == 0 and self.insight_adaptive.trim > 0.:
      carlog.info("insightBrakeAdaptive speed=%.3f prior=%.4f feedback=%.4f trim=%.4f", CS.out.vEgo, self.insight_adaptive.feed,
                  self.insight_adaptive.trim - self.insight_adaptive.feed, self.insight_adaptive.trim)
    # lowspeed_source is the Insight's last ENGINE_DATA.XMISSION_SPEED, also checked by Panda.
    use_offset = (self.insight_gas_offset and propulsion and actuators.longControlState == LongCtrlState.pid
                  and CS.lowspeed_source > 0 and not CS.out.standstill)
    output_accel = self.insight_hold.apply(self.frame, self.accel, insight_braking)
    acc_commands = hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, propulsion or insight_braking or stopping,
                                                output_accel, self.gas, self.stopping_counter, self.CP,
                                                gas_pedal_force if propulsion else 0., insight_gas_offset=use_offset,
                                                braking=insight_braking)
    can_sends.extend(acc_commands)
    # A signed coast or inactive gas word without braking can inform alpha.
    # Skipped packets break continuity via the frame check in the learner.
    state = CS.out
    gas_word = next((int.from_bytes(data[:2], "big", signed=True) for addr, data, _ in acc_commands if addr == 0x1DF), None)
    valid = (CC.enabled and CC.longActive and actuators.longControlState == LongCtrlState.pid and not insight_braking
             and state.canValid and not state.standstill and not state.gasPressed and not state.brakePressed
             and not state.stockAeb and not state.brakeHoldActive and not state.parkingBrake
             and math.isfinite(state.vEgo) and state.vEgo > 0. and math.isfinite(state.aEgo)
             and len(CC.orientationNED) == 3 and math.isfinite(CC.orientationNED[1])
             and math.isfinite(accel) and math.isfinite(gas_pedal_force) and math.isfinite(set_speed)
             and (not self.insight_gas_offset or use_offset))
    limited = ramp_limited or targetaccel != accel or self.gas >= self.params.BOSCH_GAS_LOOKUP_V[-1] - .5
    self.gasfactor = self.factor_learner.update(self.frame, self.gasfactor, accel, state.aEgo, gas_pedal_force, valid,
                                                limited or self.accel != accel, gas_word)
    self.gasalpha = self.alpha_learner.update(self.frame, self.gasalpha, accel, state.aEgo, gas_pedal_force,
                                              valid and state.vEgo >= 3., limited, gas_word, state.vEgo >= set_speed)
    self._learn_insight_wind(CC, state, acc_commands, use_offset, gas_pedal_force, wind_brake_ms2, set_speed_governed)

  def update(self, CC, CC_SP, CS, now_nanos):
    MadsCarController.update_mads(self, self.CP, CC, CC_SP)
    actuators = CC.actuators
    hud_control = CC.hudControl
    hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if hud_control.speedVisible else 255
    if self.insight:
      CS.long_active = bool(CC.longActive)
      CS.plan_accel = float(actuators.accel)
      self.dashed_lanes = CC_SP.mads.enabled if CC_SP.mads.available else hud_control.lanesVisible
      hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if 0 < CS.out.vCruise < 255 else 255
      if len(CC.orientationNED) == 3 and math.isfinite(CC.orientationNED[1]):
        self.pitch = CC.orientationNED[1]
      insight_active = self._insight_control_active(CC, CS)
      state = CS.out
      stop_valid = (insight_active and self.insight_gas_offset and self.insight_gas_offset_panda_authority
                    and actuators.longControlState in (LongCtrlState.pid, LongCtrlState.stopping) and self.override_reduction == 0.
                    and not (state.regenBraking or state.espActive or state.espDisabled or state.accFaulted or state.canTimeout)
                    and len(CC.orientationNED) == 3 and abs(CC.orientationNED[1]) < 0.10 and math.isfinite(state.aEgo)
                    and 0. <= CS.lowspeed_source < MAX_SPEED * 3.6)
      intent = self.insight_stop_intent
      held = self.stopping_counter > 0 and self.insight_braking and self.accel < 0.
      cancel_launch = self.brake_handoff.observe(self.frame, now_nanos, stop_valid, intent, state.vEgo, state.vEgoRaw,
                                                 actuators.accel, actuators.longControlState == LongCtrlState.pid, held)
      if cancel_launch and intent is not None:
        # Both fresh stop votes can precede the carControl transition. Use a
        # local stopping request for this tick, preserving the incoming message.
        request = CC.as_builder()
        request.actuators.longControlState = LongCtrlState.stopping
        request.actuators.accel = max(-.04, intent.plan, intent.model)
        CC = request.as_reader()
        actuators = CC.actuators
        CS.plan_accel = float(actuators.accel)
      self.stop_response.observe(now_nanos, intent, stop_valid, state.vEgo, state.vEgoRaw, actuators.accel,
                                 actuators.longControlState == LongCtrlState.stopping, self.insight_braking)
      self.insight_hold.observe(now_nanos, self.stop_response, intent, state.vEgo, state.vEgoRaw, actuators.accel, self.insight_braking)
      self.response_active = (
        insight_active and self.insight_gas_offset and self.insight_gas_offset_panda_authority
        and actuators.longControlState in (LongCtrlState.pid, LongCtrlState.stopping) and self.override_reduction == 0.
        and not (state.standstill or state.regenBraking or state.espActive or state.espDisabled or state.accFaulted or state.canTimeout)
        and len(CC.orientationNED) == 3 and abs(CC.orientationNED[1]) < 0.10 and math.isfinite(state.aEgo)
        and math.isfinite(actuators.accel) and abs(state.vEgo - state.vEgoRaw) < 0.28
        and 0. < state.vEgoRaw < 2.65 and 0. < state.vEgo < 2.65 and 0. < CS.lowspeed_source < 2.65 * 3.6)
      moving = self.response_active and actuators.longControlState == LongCtrlState.pid and not self.stop_response.retain
      stopping = self.response_active and self.stop_response.acquire and self.insight_braking
      self.insight_easing.observe(now_nanos, moving and self.insight_braking, intent, actuators.accel)
      self.insight_adaptive.observe(now_nanos, intent, moving, actuators.accel, stopping)
      # Observation only. A transmission-speed rebound can look like brake
      # shortfall, but ignoring that observation can mask genuine rolling.
      eligible = self.response_active and self.insight_braking and intent is not None and intent.slowing and actuators.accel < 0.
      if not eligible:
        self.insight_motion.reset()
        self.insight_motion_alert = False
      elif self.frame % 2 == 0:
        alert = self.insight_motion.update(now_nanos, state.vEgoRaw, getattr(CS, "insight_motion_sample", None), True)
        if alert and not self.insight_motion_alert and self.frame - self.insight_motion_log_frame >= 100:
          self.insight_motion_log_frame = self.frame
          carlog.info("insightMotionShadow assisted=%d raw=%.3f filtered=%.3f trim=%.4f",
                      self.insight_motion.assisted, state.vEgoRaw, state.vEgo, self.insight_adaptive.trim)
        self.insight_motion_alert = alert
      self.insight_stop_intent = None
      if not self.response_active or actuators.accel >= 0.:
        self.response.reset()
      else:
        self.response.observe_creep(self.insight_creep_target if state.vEgo < 0.44704 else 0., now_nanos)  # 1 mph
      if not insight_active:
        self._insight_override(CC, CS.out)
      elif (actuators.longControlState != LongCtrlState.pid or CS.out.standstill or
            (self.insight_gas_offset and (not self.insight_gas_offset_panda_authority or not CS.lowspeed_source > 0.))):
        # Even if permission returns before the next ACC send, restart the full delay.
        self.factor_learner.reset()
    pcm_cancel_cmd = CC.cruiseControl.cancel

    if CC.longActive:
      accel = actuators.accel
      gas, brake = compute_gas_brake(actuators.accel, CS.out.vEgo, self.CP)
    else:
      accel = 0.0
      gas, brake = 0.0, 0.0

    # *** rate limit steer ***
    limited_torque = rate_limit(actuators.torque, self.last_torque, -self.params.STEER_DELTA_DOWN * DT_CTRL,
                                self.params.STEER_DELTA_UP * DT_CTRL)
    self.last_torque = limited_torque if self.angle_sender is None else 0.0

    # *** apply brake hysteresis ***
    pre_limit_brake, self.braking, self.brake_steady = actuator_hysteresis(brake, self.braking, self.brake_steady)

    # *** rate limit after the enable check ***
    self.brake_last = rate_limit(pre_limit_brake, self.brake_last, -2., DT_CTRL)

    # vehicle hud display, wait for one update from 10Hz 0x304 msg
    alert_fcw, alert_steer_required = process_hud_alert(hud_control.visualAlert)

    # **** process the car messages ****

    # steer torque is converted back to CAN reference (positive when steering right)
    apply_torque = int(np.clip(-limited_torque, -1.0, 1.0) * self.params.STEER_MAX)
    if self.atm_image:
      lookup = (-self.params.STEER_MAX, 0, self.params.STEER_MAX)
      apply_torque = int(np.interp(-self.last_torque * self.params.STEER_MAX, lookup, lookup))
    elif self.eps_mod_lookup is not None:
      apply_torque = EpsModCarController.get_apply_torque(self, limited_torque)

    # Send CAN commands
    can_sends = []

    # tester present - w/ no response (keeps radar disabled)
    if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS) and self.CP.openpilotLongitudinalControl:
      if self.frame % 10 == 0:
        can_sends.append(make_tester_present_msg(0x18DAB0F1, 1, suppress_response=True))

    # Send steering command.
    if self.angle_sender is not None:
      settings = current_settings(self.modified_eps_settings)
      lkas_active = CC.latActive and not below_min_steer_speed(CS.out.vEgo, settings.min_steer_speed_mph)
      ready = CS.eps_cal_status.angle_ready and CS.linear_angle.steer_ok
      self.apply_angle_raw, sent = self.angle_sender.update(
        lkas_active, actuators.steeringAngleDeg, CS.out.steeringAngleDeg, CS.out.vEgo, ready,
        CS.out.steeringRateDeg, ENGAGE_FADE_S, rate_limit_deg_s=settings.angle_rate_limit_deg_s)
      can_sends.append(hondacan.create_atm_steering_control(self.packer, self.CAN, self.apply_angle_raw, V3_DRIVE if sent else V3_STANDBY))
      CS.eps_cal_status.note_angle_request(sent)
      apply_torque = 0
    else:
      can_sends.append(hondacan.create_steering_control(self.packer, self.CAN, apply_torque, CC.latActive, self.tja_control))

    # wind brake from air resistance decel at high speed
    wind_brake = np.interp(CS.out.vEgo, [0.0, 2.3, 35.0], [0.001, 0.002, 0.15])
    # all of this is only relevant for HONDA NIDEC
    max_accel = np.interp(CS.out.vEgo, self.params.NIDEC_MAX_ACCEL_BP, self.params.NIDEC_MAX_ACCEL_V)
    # TODO this 1.44 is just to maintain previous behavior
    pcm_speed_BP = [-wind_brake,
                    -wind_brake * (3 / 4),
                    0.0,
                    0.5]
    # The Honda ODYSSEY seems to have different PCM_ACCEL
    # msgs, is it other cars too?
    if self.CP_SP.enableGasInterceptor or not CC.longActive:
      pcm_speed = 0.0
      pcm_accel = int(0.0)
    elif self.CP.flags & HondaFlags.NIDEC_ALT_PCM_ACCEL:
      pcm_speed_V = [0.0,
                     np.clip(CS.out.vEgo - 3.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 0.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(np.interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(1.0 * self.params.NIDEC_GAS_MAX)
    else:
      pcm_speed_V = [0.0,
                     np.clip(CS.out.vEgo - 2.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 2.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(np.interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(np.clip((accel / 1.44) / max_accel, 0.0, 1.0) * self.params.NIDEC_GAS_MAX)

    if not self.CP.openpilotLongitudinalControl:
      if self.frame % 2 == 0 and not (self.CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)):
        can_sends.append(hondacan.create_bosch_supplemental_1(self.packer, self.CAN))
      # If using stock ACC, spam cancel command to kill gas when OP disengages.
      if pcm_cancel_cmd:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.CANCEL, self.CP))
      elif CC.cruiseControl.resume:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.RES_ACCEL, self.CP))

    else:
      # Send gas and brake commands.
      if self.frame % 2 == 0:
        ts = self.frame * DT_CTRL

        if self.insight:
          self._insight_acc(CC, CS, accel, can_sends, insight_active, intent)
        elif self.CP.flags & HondaFlags.BOSCH:
          self.accel = float(np.clip(accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
          self.gas = float(np.interp(accel, self.params.BOSCH_GAS_LOOKUP_BP, self.params.BOSCH_GAS_LOOKUP_V))

          stopping = actuators.longControlState == LongCtrlState.stopping
          self.stopping_counter = self.stopping_counter + 1 if stopping else 0
          can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, CC.longActive, self.accel, self.gas,
                                                        self.stopping_counter, self.CP))
        else:
          apply_brake = np.clip(self.brake_last - wind_brake, 0.0, 1.0)
          apply_brake = int(np.clip(apply_brake * self.params.NIDEC_BRAKE_MAX, 0, self.params.NIDEC_BRAKE_MAX - 1))
          pump_on, self.last_pump_ts = brake_pump_hysteresis(apply_brake, self.apply_brake_last, self.last_pump_ts, ts)

          pcm_override = True
          can_sends.append(hondacan.create_brake_command(self.packer, self.CAN, apply_brake, pump_on,
                                                         pcm_override, pcm_cancel_cmd, alert_fcw,
                                                         CS.stock_brake, self.CP_SP))
          self.apply_brake_last = apply_brake
          self.brake = apply_brake / self.params.NIDEC_BRAKE_MAX

          can_sends.extend(GasInterceptorCarController.update_gas_interceptor(self, CC, CS, gas, brake, wind_brake, self.packer, self.frame))

    # Send dashboard UI commands.
    if self.frame % 10 == 0:
      if self.CP.openpilotLongitudinalControl:
        # On Nidec, this also controls longitudinal positive acceleration
        can_sends.append(hondacan.create_acc_hud(self.packer, self.CAN.pt, self.CP, CC.enabled, pcm_speed, pcm_accel,
                                                 hud_control, hud_v_cruise, CS.is_metric, CS.acc_hud))

      steering_available = CS.out.cruiseState.available and CS.out.vEgo > max(self.params.STEER_GLOBAL_MIN_SPEED, self.CP.minSteerSpeed)
      steer_maxed = self.insight and abs(apply_torque) >= int(self.params.STEER_MAX)
      can_sends.extend(hondacan.create_lkas_hud(self.packer, self.CAN.lkas, self.CP, hud_control, CC.latActive and not steer_maxed,
                                                steering_available, alert_steer_required, CS.lkas_hud, self.dashed_lanes))

      if self.CP.openpilotLongitudinalControl:
        # TODO: combining with create_acc_hud block above will change message order and will need replay logs regenerated
        if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS):
          can_sends.append(hondacan.create_radar_hud(self.packer, self.CAN.pt))
        if self.CP.carFingerprint == CAR.HONDA_CIVIC_BOSCH:
          can_sends.append(hondacan.create_legacy_brake_command(self.packer, self.CAN.pt))
        if not (self.CP.flags & HondaFlags.BOSCH):
          self.speed = pcm_speed
          if not self.CP_SP.enableGasInterceptor:
            self.gas = pcm_accel / self.params.NIDEC_GAS_MAX

    # Intelligent Cruise Button Management
    can_sends.extend(IntelligentCruiseButtonManagementInterface.update_icbm(self, CC_SP, self.packer, self.frame,
                                                                       self.last_button_frame, self.CAN))

    new_actuators = actuators.as_builder()
    if self.angle_sender is not None:
      new_actuators.steeringAngleDeg = self.angle_sender.out_angle
    if not self.atm_image:
      new_actuators.speed = self.speed
      new_actuators.gas = self.gas
      new_actuators.brake = self.brake
    new_actuators.accel = self.insight_hold.output if self.insight else self.accel
    new_actuators.torque = self.last_torque
    new_actuators.torqueOutputCan = apply_torque

    if self.insight and self.frame % 6000 == 0:
      self.param_writer.put_many(self._gas_learner_snapshot())
    self.frame += 1
    return new_actuators, can_sends
