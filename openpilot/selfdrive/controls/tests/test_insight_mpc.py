"""Model-predicted lead acceleration and the radar-only compatibility path."""
import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, STOP_DISTANCE, T_IDXS, get_jerk_factor
from openpilot.selfdrive.modeld.constants import ModelConstants


def radar_lead(distance=100., speed=0., confidence=1.):
  return log.RadarState.LeadData(dRel=distance, vLead=speed, aLeadK=0., aLeadTau=1.5, modelProb=confidence, present=True)


def model(*trajectories):
  message = log.ModelDataV2()
  for lead, samples in zip(message.init('leadsV3', len(trajectories)), trajectories, strict=True):
    lead.a = samples
  return message


@pytest.mark.parametrize("wrong", [[], [1.], [1.] * 7, [float('nan')] * 6, [float('inf')] * 6])
def test_unavailable_acceleration_uses_the_radar_trajectory(wrong):
  mpc = LongitudinalMpc(insight=True)
  lead = radar_lead()
  expected = mpc.process_lead(None, lead)
  np.testing.assert_array_equal(mpc.process_lead(model(wrong).leadsV3[0], lead), expected)


@pytest.mark.parametrize("slot", [0, 1])
def test_independent_slots_and_radar_confidence_gate(slot):
  other = log.RadarState.LeadData()
  lead = radar_lead(distance=10., speed=1., confidence=0.5)
  leads = [other, other]
  leads[slot] = lead
  radar = log.RadarState(leadOne=leads[0], leadTwo=leads[1])
  mpc = LongitudinalMpc(insight=True)
  positive = [1.] * len(ModelConstants.LEAD_T_IDXS)
  trajectories = [[]] * slot + [positive]
  md = model(*trajectories)  # One-slot messages can still provide usable leadOne data.
  mpc.update(None, radar)
  radar_obstacle = mpc.params[:, 2].copy()
  mpc.update(md, radar)
  np.testing.assert_array_equal(mpc.params[:, 2], radar_obstacle)
  (radar.leadOne if slot == 0 else radar.leadTwo).modelProb = 0.51
  mpc.update(md, radar)
  assert mpc.params[-1, 2] > radar_obstacle[-1]
  mpc.update(model(), radar)
  np.testing.assert_array_equal(mpc.params[:, 2], radar_obstacle)


@pytest.mark.parametrize(("required_decel", "radar_weight"), [(2., 0.), (3., .5), (4., 1.)])
def test_hard_braking_blends_only_towards_the_closer_obstacle(required_decel, radar_weight):
  mpc = LongitudinalMpc(insight=True)
  mpc.set_cur_state(18., 0.)
  lead = radar_lead(distance=STOP_DISTANCE + 18.**2 / (2. * required_decel))
  predicted = model([9.] * 6).leadsV3[0]  # Model acceleration clips to +2 before the radar residual is applied.
  radar = mpc.process_lead(None, lead)
  fused = mpc.integrate_lead(lead.dRel, 0., 2. * (1. - np.exp(-T_IDXS / 2.)))
  np.testing.assert_allclose(mpc.process_lead(predicted, lead), (1. - radar_weight) * fused + radar_weight * radar)


@pytest.mark.parametrize("name,expected,jerk_factor", [("aggressive", 1.25, .5), ("standard", 1.45, 1.), ("relaxed", 1.45, 1.)])
def test_following_time(name, expected, jerk_factor):
  personality = getattr(log.LongitudinalPersonality, name)
  assert get_jerk_factor(personality) == jerk_factor
  for insight in (False, True):
    mpc = LongitudinalMpc(insight=insight)
    mpc.update(None, log.RadarState(leadOne=radar_lead()), personality=personality)
    assert mpc.solution_status == 0
    np.testing.assert_array_equal(mpc.params[:, 4], expected)


@pytest.mark.parametrize("slot", ["leadOne", "leadTwo"])
@pytest.mark.parametrize("insight,lead_accel,changed", [(False, -5., False), (True, -3.5, False), (True, -5., True)])
def test_relaxed_hard_braking_scope(slot, insight, lead_accel, changed):
  mpc = LongitudinalMpc(insight=insight)
  mpc.set_cur_state(30., 0.)
  lead = radar_lead(distance=80., speed=25.)
  lead.aLeadK = lead_accel
  lead.aLeadTau = .25
  radar = log.RadarState(**{slot: lead})
  optimistic = [2.] * len(ModelConstants.LEAD_T_IDXS)
  md = model(optimistic, optimistic)

  def obstacle(personality):
    mpc.update(md, radar, personality=personality)
    assert mpc.solution_status == 0
    return mpc.params[:, 2].copy()

  standard = obstacle(log.LongitudinalPersonality.standard)
  relaxed = obstacle(log.LongitudinalPersonality.relaxed)
  np.testing.assert_array_equal(obstacle(log.LongitudinalPersonality.aggressive), standard)
  if changed:
    assert np.all(relaxed <= standard + 1e-9)
    assert np.any(relaxed < standard - .01)
  else:
    np.testing.assert_array_equal(relaxed, standard)

  # Losing the model match must immediately restore the radar-only path.
  getattr(radar, slot).modelProb = .5
  low_confidence = obstacle(log.LongitudinalPersonality.relaxed)
  mpc.update(None, radar, personality=log.LongitudinalPersonality.relaxed)
  np.testing.assert_array_equal(mpc.params[:, 2], low_confidence)
