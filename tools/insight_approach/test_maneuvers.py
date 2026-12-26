"""Artificial traces covering the boundaries of a stop or moving queue."""

import unittest
from dataclasses import replace

if __package__:
  from .maneuvers import MPH, compare_tracking, pauses
else:
  from maneuvers import MPH, compare_tracking, pauses


class TestPauses(unittest.TestCase):
  def test_stop_spanning_lead_acceleration(self):
    # The lead starts accelerating at sample 8. Truncating the speed
    # array there would erase most of an ongoing stop.
    speeds = [.4] * 5 + [.01] * 55 + [.3] * 10
    event, = pauses(speeds)
    self.assertTrue(event.crosses(8))
    self.assertFalse(event.confirmed_before(8))
    self.assertTrue(event.confirmed)
    self.assertFalse(event.left_censored or event.right_censored)
    self.assertAlmostEqual(event.observed_span_s, 1.08)
    self.assertFalse(event.crosses(5) or event.crosses(60))

  def test_extension_provides_last_confirmation_sample(self):
    original = [1.] * 3 + [0.] * 50
    event, = pauses(original)
    self.assertFalse(event.confirmed)
    self.assertTrue(event.right_censored)
    extended, = pauses(original + [0.])
    self.assertFalse(extended.confirmed_before(len(original)))
    self.assertTrue(extended.confirmed_before(len(original) + 1))
    self.assertAlmostEqual(extended.observed_span_s, 1.)

  def test_brief_dips_and_exact_threshold(self):
    a, b = pauses([0., .05, .02, .06])
    self.assertTrue(a.left_censored)
    self.assertEqual(replace(a, start=2, end=3, left_censored=False), b)
    self.assertFalse(a.confirmed or b.confirmed)
    self.assertEqual(pauses([]), ())

  def test_invalid_speed(self):
    for v in (-.2, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        pauses([1., v])


class TestComparisons(unittest.TestCase):
  def test_early_rest_preserves_both_fixed_scores(self):
    speed = [.3] * 19
    other = speed.copy()
    other[-1] = 0.
    pair = compare_tracking(speed, [-.25] * 19, [-.5] * 19, speed, other, limit=MPH)
    self.assertEqual((pair.reference.samples, pair.candidate.samples), (1, 1))
    self.assertEqual(pair.only_candidate_near_rest, 1)
    self.assertAlmostEqual(pair.candidate.planner_mae, 1.25)
    self.assertAlmostEqual(pair.candidate.model_mae, 1.)
    self.assertEqual(pair.reference_moving.samples, 1)
    self.assertEqual(pair.candidate_moving.samples, 0)
    self.assertIsNone(pair.reference_matched.planner_mae)
    self.assertIsNone(pair.candidate_matched.model_mae)

  def test_speed_match_changes_only_diagnostic_cohort(self):
    v = [.4] * 19
    args = v, [-.2] * 19, [-.1] * 19, v, [.33] * 19
    tight = compare_tracking(*args)
    broad = compare_tracking(*args, tolerance=.1)
    self.assertEqual(tight.reference, broad.reference)
    self.assertEqual(tight.candidate_matched.samples, 0)
    self.assertEqual(broad.candidate_matched.samples, 1)
    self.assertEqual(broad.reference_matched, broad.candidate_matched)

  def test_no_padding_and_missing_reference(self):
    v = [.4] * 18
    self.assertIsNone(compare_tracking(v, [-.3] * 18, v, v, v).candidate.planner_mae)
    for ref in (v[:-1], [float("nan")] + v[1:]):
      with self.assertRaises(ValueError):
        compare_tracking(v, v, ref, v, v)


if __name__ == "__main__":
  unittest.main()
