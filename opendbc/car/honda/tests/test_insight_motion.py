import math

import pytest

from opendbc.can import CANPacker
from opendbc.car import Bus
from opendbc.car.honda.insight_motion import MotionQuality, MotionSignal
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.tests.insight_helpers import INSIGHT, eps, startup
from opendbc.car.honda.values import DBC

DBC_NAME = DBC[INSIGHT][Bus.pt]
NOW = 1_000_000_000
STEP = 20_000_000


def sample(i, word):
  return NOW + STEP * i - 5_000_000, word


def approach(with_can=True, declining=True, transition=True):
  q = MotionQuality()
  for i in range(11):
    word = -30 if i < 9 and transition else 120
    speed = .50 - .022 * i if declining else .28
    assert not q.update(NOW + STEP * i, speed, sample(i, word) if with_can else None, True)
  return q


def test_can_only_qualifies_an_early_rebound():
  t = NOW + STEP * 11
  q = approach()
  assert q.update(t, .32, sample(11, 120), True)
  assert not q.update(t + STEP, .32, None, True)
  assert not approach(False).update(t, .32, None, True)
  assert not approach(transition=False).update(t, .32, sample(11, 120), True)
  assert not approach(declining=False).update(t, .35, sample(11, 120), True)
  assert not approach().update(t, .27, sample(11, 120), True)


@pytest.mark.parametrize("invalid", [None, (NOW, 140), (NOW + 12 * STEP, 140), sample(10, 123), sample(11, math.nan), sample(11, 2001)])
def test_bad_word_cancels_early_warning_but_preserves_speed_check(invalid):
  q = approach()
  assert not q.update(NOW + STEP * 11, .32, invalid, True)
  assert not q.update(NOW + STEP * 12, .32, sample(12, 120), True)
  assert q.update(NOW + STEP * 13, .35, None, True)


def test_fallback_has_bounded_duration_and_deadband():
  q = approach(False)
  for i in range(11, 25):
    assert q.update(NOW + STEP * i, .49 if i == 12 else .35, None, True) == (i < 20)
  assert not approach(False).update(NOW + STEP * 11, .49, None, True)


@pytest.mark.parametrize("raw,eligible,interval", [
  (math.nan, True, STEP), (0., True, STEP), (.50, True, STEP), (.32, False, STEP), (.32, True, 0), (.32, True, 50_000_000),
])
def test_interruptions_invalidate_motion_flag(raw, eligible, interval):
  q = approach()
  t = NOW + 11 * STEP
  assert q.update(t, .35, None, True)
  assert not q.update(t + interval, raw, None, eligible)
  assert not q.update(t + interval + STEP, .35, None, True)


@pytest.mark.parametrize("damage", ["length", "checksum", "counter", "clock"])
def test_optional_packet_rejected_even_between_acc_sends(damage):
  source = MotionSignal(DBC_NAME, 1)
  packer = CANPacker(DBC_NAME)
  previous = b""
  for i in range(17):
    t = NOW + i * 10_000_000
    addr, data, bus = packer.make_can_msg("GAS_PEDAL_2", 1, {"ENGINE_TORQUE_ESTIMATE": -32})
    if i == 7:
      if damage == "length":
        data = data[:-1]
      elif damage == "checksum":
        data = bytes([data[0] ^ 1]) + data[1:]
      elif damage == "counter":
        data = previous
      elif damage == "clock":
        t -= 10_000_000
    result = source.update([(t, [(addr, data, bus)])])
    if i in (6, 16):
      assert result == (t, -32)
    if i in (7, 8):
      assert result is None
    previous = data


def test_valid_frames_in_one_batch_use_the_last_word():
  source = MotionSignal(DBC_NAME, 1)
  packer = CANPacker(DBC_NAME)
  frames = [packer.make_can_msg("GAS_PEDAL_2", 1, {"ENGINE_TORQUE_ESTIMATE": i}) for i in range(9)]
  for i in range(7):
    source.update([(NOW + i * 10_000_000, [frames[i]])])
  t = NOW + 7 * 10_000_000
  assert source.update([(t, frames[7:])]) == (t, 8)
  assert source.update([(t, [frames[-1]])]) is None


@pytest.mark.parametrize("signed", [False, True])
def test_word_observer_is_optional_and_independent_of_required_parsers(signed):
  cp, sp = startup([eps()], alpha=True, InsightGasOffsetDriveEnabled=signed)
  ci = CarInterface(cp, sp)
  pt = ci.can_parsers[Bus.pt]
  packer = CANPacker(DBC_NAME)
  for i in range(7):
    msg = packer.make_can_msg("GAS_PEDAL_2", pt.bus, {"ENGINE_TORQUE_ESTIMATE": 125})
    t = NOW + i * 10_000_000
    ci.update([(t, [msg])])
  assert 0x130 not in pt.addresses
  if signed:
    assert ci.CS.insight_motion_sample == (t, 125)
    # A different bus must not refresh a stale sample.
    addr, data, _ = msg
    ci.update([(t + STEP, [(addr, data, pt.bus + 1)])])
    assert ci.CS.insight_motion_sample == (t, 125)
  else:
    assert ci.motion_signal is None
    assert not hasattr(ci.CS, "insight_motion_sample")
