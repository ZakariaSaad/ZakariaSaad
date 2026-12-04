"""Insight TXM rack geometry and its shared Bosch Panda model (row 1)."""
from dataclasses import dataclass

from opendbc.car.honda.values import CAR

ANGLE_PROFILE_SHIFT = 13
ISO_LATERAL_ACCEL = 3.0
MAX_LATERAL_ACCEL = ISO_LATERAL_ACCEL + 9.81 * 0.06  # panda's ~3.6 m/s^2 (road roll)
MAX_ANGLE_LINEAR = 578.4  # deg, panda's cap (HONDA_ANGLE_MAX_LINEAR)


@dataclass(frozen=True)
class AngleProfile:
  """a panda row (honda.h HONDA_ANGLE_VM_PARAMS[index - 1])"""
  index: int
  slip_factor: float
  steer_ratio: float
  wheelbase: float


@dataclass(frozen=True)
class OwnGeometry:
  """a platform's own on-center vehicle model: its EPS clamp (at 4.0 m/s^2) and paramsd's starting ratio come from this"""
  steer_ratio: float  # on-center: what paramsd learns on that platform's routes (not the CarSpecs ratio of a VGR rack)
  wheelbase: float    # CarSpecs
  slip_factor: float  # calc_slip_factor(VehicleModel(CP))


# The Insight's measured on-center ratio is distinct from the tighter shared safety row.
OWN_GEOMETRY = {CAR.HONDA_INSIGHT: OwnGeometry(17.66, 2.70, -0.00074)}
ANGLE_PROFILES = {CAR.HONDA_INSIGHT: AngleProfile(1, -0.000782, 16.28, 2.66)}


def own_geometry(CP) -> OwnGeometry | None:
  return OWN_GEOMETRY.get(CP.carFingerprint)


def angle_profile(CP) -> AngleProfile | None:
  return ANGLE_PROFILES.get(CP.carFingerprint)


def safety_param_bits(profile: AngleProfile) -> int:
  return profile.index << ANGLE_PROFILE_SHIFT


def vm_angle_limit(v_ego: float, profile: AngleProfile, accel: float = MAX_LATERAL_ACCEL) -> float:
  """steering-wheel angle (deg, linear) for a lateral acceleration at speed, the panda vehicle model, capped"""
  v = max(v_ego, 1.0)
  deg = accel / v ** 2 * profile.steer_ratio * profile.wheelbase * (1.0 - profile.slip_factor * v ** 2) * 57.29577951308232
  return min(deg, MAX_ANGLE_LINEAR)
