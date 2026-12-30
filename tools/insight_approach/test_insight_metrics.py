"""Synthetic unit tests for the offline 50 Hz brake diagnostics."""

import unittest
from dataclasses import replace

if __package__:
  from .insight_metrics import Sample, score_braking
else:
  from insight_metrics import Sample, score_braking


def constant(n: int) -> list[Sample]:
  return [Sample(i / 50, 1., -.4, True, -.25) for i in range(n)]


class TestInsightMetrics(unittest.TestCase):
  def test_empty_and_initially_braking(self):
    for samples in ([], constant(1), constant(20)):
      result = score_braking(samples)
      self.assertEqual(result.edges, ())
      self.assertIsNone(result.unmatched_release)
    self.assertIsNone(score_braking([]).moving.back_and_forth_per_second)
    self.assertEqual(score_braking(constant(6)).moving.back_and_forth_per_second, 0.)

  def test_gap_pairing_and_unmatched_release(self):
    samples = constant(10)
    for i in (0, 2, 3, 4, 6, 9):
      samples[i] = replace(samples[i], brake=False)
    samples[3] = replace(samples[3], speed=1.4)
    samples[5] = replace(samples[5], speed=.8)
    result = score_braking(samples)
    self.assertEqual([(e.index, e.kind, e.release_index) for e in result.edges], [
      (1, "first", None), (2, "release", None), (5, "reapply", 2),
      (6, "release", None), (7, "reapply", 6), (9, "release", None),
    ])
    self.assertAlmostEqual(result.edges[2].gap_speed_change, -.2)
    self.assertAlmostEqual(result.edges[2].gap_peak_gain, .4)
    self.assertEqual(result.unmatched_release, 9)
    self.assertIsNone(result.edges[0].gap_speed_change)
    self.assertEqual(result.edges[-1].response, ())

  def test_variation_does_not_bridge_off_packets_or_phases(self):
    samples = constant(9)
    for i, cmd in enumerate((-.2, -.4, -.3, 0., -.6, -.4, -.6, -.9, -.7)):
      samples[i] = replace(samples[i], command=cmd, brake=i != 3, speed=1. if i < 6 else .05)
    result = score_braking(samples)
    self.assertAlmostEqual(result.moving.seconds, .06)
    self.assertAlmostEqual(result.moving.total, .5)
    self.assertAlmostEqual(result.moving.absolute_net_by_run, .3)
    self.assertAlmostEqual(result.moving.back_and_forth_per_second, .2 / .06)
    self.assertAlmostEqual(result.near_rest.seconds, .06)
    self.assertAlmostEqual(result.near_rest.buildup, .5)
    self.assertAlmostEqual(result.near_rest.unloading, .2)
    self.assertAlmostEqual(result.near_rest.back_and_forth, .4)

  def test_monotonic_hold_is_not_oscillation(self):
    samples = [replace(s, speed=0., command=-.02 * i) for i, s in enumerate(constant(51))]
    result = score_braking(samples)
    self.assertAlmostEqual(result.near_rest.total, 1.)
    self.assertAlmostEqual(result.near_rest.back_and_forth, 0.)
    self.assertEqual(result.near_rest.unloading, 0.)
    self.assertIsNone(result.moving.back_and_forth_per_second)

  def test_response_uses_each_bin_start_and_observed_clearance(self):
    samples = constant(33)
    samples[1] = replace(samples[1], brake=False)
    samples[2] = replace(samples[2], clearance=6.)
    samples[12] = replace(samples[12], speed=.98, request=-.5)
    samples[22] = replace(samples[22], speed=.78, request=-.2)
    samples[32] = replace(samples[32], speed=.74, clearance=4.)
    event = score_braking(samples).edges[1]
    self.assertEqual(event.kind, "reapply")
    self.assertEqual(len(event.response), 3)
    for response, expected in zip(event.response, (.15, -.5, 0.), strict=True):
      self.assertAlmostEqual(response.error, expected)
      self.assertAlmostEqual(response.absolute_error, abs(expected))
      self.assertTrue(response.uninterrupted)
    self.assertAlmostEqual(event.peak_jerk, 4.5)
    self.assertEqual((event.minimum_clearance, event.clearance_samples, event.observed_samples), (4., 2, 31))

  def test_partial_response_and_interrupted_braking(self):
    samples = constant(31)
    samples[0] = replace(samples[0], brake=False)
    samples[11] = replace(samples[11], brake=False)
    edge = score_braking(samples).edges[0]
    self.assertEqual([r.uninterrupted for r in edge.response], [True, False])
    self.assertIsNone(edge.peak_jerk)
    self.assertIsNone(edge.minimum_clearance)
    self.assertEqual(edge.observed_samples, 30)

  def test_invalid_trace_rejected(self):
    samples = constant(4)
    for field, val in (("time", .04), ("time", .0), ("command", float("nan")),
                       ("clearance", float("inf")), ("request", float("inf")), ("brake", 2)):
      with self.subTest(field=field), self.assertRaises(ValueError):
        score_braking([samples[0], replace(samples[1], **{field: val})])


if __name__ == "__main__":
  unittest.main()
