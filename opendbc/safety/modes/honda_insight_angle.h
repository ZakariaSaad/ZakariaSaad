#ifndef SAFETY_MODES_HONDA_INSIGHT_ANGLE_H
#define SAFETY_MODES_HONDA_INSIGHT_ANGLE_H

// Insight TXM-A040 Honda ATM protocol v3. Safety profile 1 is the donor's conservative
// shared CR-V/Insight model, distinct from the Insight model used by the controller.
#define HONDA_PARAM_MEPS_ANGLE 4096U
#define HONDA_ANGLE_PROFILE_MASK 0xE000U
#define HONDA_ANGLE_PROFILE_INSIGHT 0x2000U
#define HONDA_ANGLE_MAX_LINEAR 5784  // 0.1 degrees

// Called only for checksum/counter-checked messages from the powertrain bus.
static void honda_angle_rx(const CANPacket_t *msg) {
  if (msg->addr == 0x158U) {
    UPDATE_VEHICLE_SPEED((float)GET_BYTES_BE(msg, 0, 2) * 0.01f / 3.6f);
  }
  if (msg->addr == 0x6A2U) {
    const int lin = to_signed(GET_BYTES_BE(msg, 0, 2), 16);
    // Seed the entire measurement window at the actual wheel position on the first sample.
    const int count = safety.honda_angle_meas_seen ? 1 : MAX_SAMPLE_VALS;
    for (int i = 0; i < count; i++) {
      update_sample(&safety.angle_meas, lin);
    }
    safety.honda_angle_meas_seen = true;
    safety.honda_angle_meas_ts = safety_ts;
  }
}

static float honda_angle_jump_limit(float speed) {
  static const float V[9] = {0., 5., 8., 10., 12., 15., 20., 25., 30.};
  static const float JUMP[9] = {40., 40., 31., 25., 19., 10., 10., 10., 10.};  // 0.1 deg/frame
  float jump = JUMP[8];
  for (int i = 0; i < 8; i++) {
    if (speed < V[i + 1]) {
      jump = JUMP[i] + ((JUMP[i + 1] - JUMP[i]) * (speed - V[i]) / (V[i + 1] - V[i]));
      break;
    }
  }
  return jump;
}

static bool honda_angle_tx_violation(const CANPacket_t *msg) {
  static const AngleSteeringLimits RT_LIMITS = {.frequency = 100U};
  static const AngleSteeringParams VM = {.slip_factor = -0.000782f, .steer_ratio = 16.28f, .wheelbase = 2.66f};
  const int target = to_signed(GET_BYTES_BE(msg, 0, 2), 16);
  const uint8_t b2 = msg->data[2];
  const bool steering = b2 == 0x4CU;  // DRIVE
  const bool standby = (b2 == 0x0DU) && (target == 0);
  const bool marker = (b2 & 0x0CU) == 0x0CU;
  const bool lateral_allowed = safety.controls_allowed || safety.controls_allowed_lateral;
  bool violation = msg->data[3] != 0U;

  if (!lateral_allowed || !steering) {
    violation |= (target != 0) || GET_BIT(msg, 23U) || GET_BIT(msg, 21U);
    violation |= marker && !standby;
    safety.rt_angle_msgs = 0U;
    safety.ts_angle_check_last = safety_ts;
  } else {
    const float speed = safety_max_float(vehicle_speed_ms(safety.vehicle_speed.min) - 1.0f, 1.0f);
    const float max_accel = ISO_LATERAL_ACCEL + (EARTH_G * AVERAGE_ROAD_ROLL);
    const float curvature_factor = get_curvature_factor(speed, VM);
    const float max_angle = get_angle_from_curvature(max_accel / (speed * speed), curvature_factor, VM) * 10.0f;
    const float lim = (max_angle < (float)HONDA_ANGLE_MAX_LINEAR) ? max_angle : (float)HONDA_ANGLE_MAX_LINEAR;
    // The jerk step (~3.6 m/s^3 at 100 Hz) is also bounded by the EPS jump table.
    const float jump = honda_angle_jump_limit(speed);
    const float step = lim / 100.0f;
    const int step_can = limit_to_can((step < jump) ? step : jump, 1.0f, 1.0f);
    const int lim_can = limit_to_can(lim, 1.0f, 1.0f);
    const int hi = safety.honda_angle_from_wheel ?
                   safety_clamp_int(safety.angle_meas.max, -HONDA_ANGLE_MAX_LINEAR, HONDA_ANGLE_MAX_LINEAR) : safety.desired_angle_last;
    const int lo = safety.honda_angle_from_wheel ?
                   safety_clamp_int(safety.angle_meas.min, -HONDA_ANGLE_MAX_LINEAR, HONDA_ANGLE_MAX_LINEAR) : safety.desired_angle_last;
    violation |= !safety_setup.honda_angle_insight || !safety.honda_angle_meas_seen ||
                 (safety_get_ts_elapsed(safety_ts, safety.honda_angle_meas_ts) > 50000U);
    violation |= safety_max_limit_check(target, hi + step_can, lo - step_can);
    violation |= safety_max_limit_check(target, lim_can, -lim_can);
    violation |= rt_angle_rate_limit_check(RT_LIMITS);
  }
  safety.desired_angle_last = target;
  safety.honda_angle_from_wheel = violation || !lateral_allowed || !steering;
  return violation;
}

#endif  // SAFETY_MODES_HONDA_INSIGHT_ANGLE_H
