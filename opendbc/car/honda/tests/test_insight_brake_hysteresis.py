import unittest

from opendbc.car.honda.nidec_long_helpers import (INSIGHT_BRAKE_FORCE_ON, INSIGHT_BRAKE_FORCE_RELEASE,
                                                  governing_set_speed, nidec_set_speed_governed, update_insight_braking)


class TestInsightBrakeHysteresis(unittest.TestCase):
  def test_enter_release_hold(self):
    b = False
    for force, want in [(0.3, False), (-0.05, False), (-0.12, False), (-0.121, True), (-0.05, True), (-0.021, True),
                        (-0.02, True), (-0.019, False), (-0.05, False), (0.1, False)]:
      b = update_insight_braking(b, force, True)
      self.assertEqual(b, want, force)
    self.assertLess(INSIGHT_BRAKE_FORCE_ON, INSIGHT_BRAKE_FORCE_RELEASE)

  def test_reset_when_not_active(self):
    self.assertFalse(update_insight_braking(True, -1.0, False))
    self.assertFalse(update_insight_braking(False, -1.0, False))

  def test_set_speed_fallback(self):
    self.assertEqual(governing_set_speed(0.0, 25.0), 25.0)
    self.assertEqual(governing_set_speed(30.0, 25.0), 30.0)
    # cruiseState.speed 0 used to make the guard always true; with setSpeed 25 it is true only near the set speed
    self.assertTrue(nidec_set_speed_governed(24.0, governing_set_speed(0.0, 25.0)))
    self.assertFalse(nidec_set_speed_governed(15.0, governing_set_speed(0.0, 25.0)))


if __name__ == "__main__":
  unittest.main()
