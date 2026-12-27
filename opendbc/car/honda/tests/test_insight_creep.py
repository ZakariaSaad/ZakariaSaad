from types import SimpleNamespace as NS

import pytest

from opendbc.car.honda.insight_response import Response, no_lead_decel


class Messages(dict):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.logMonoTime = dict.fromkeys(self, 1_000_000_000)
    self.alive = dict.fromkeys(self, True)
    self.valid = dict.fromkeys(self, True)


def test_no_lead_decel():
  model = NS(action=NS(desiredAcceleration=-.2), leadsV3=[None, None])
  plan = NS(aTarget=-.2, hasLead=False, modelMonoTime=1_000_000_000)
  errors = NS(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False)
  radar = NS(leadOne=NS(present=False), leadTwo=NS(present=False), mdMonoTime=1_000_000_000, radarErrors=errors)
  sm = Messages(modelV2=model, longitudinalPlan=plan, radarState=radar)
  controls = Messages(carControl=None)
  now = 1_050_000_000
  assert no_lead_decel(sm, controls, now)
  for source in (sm, controls):
    for key in source:
      for fields, value in ((source.valid, False), (source.alive, False), (source.logMonoTime, now + 1),
                            (source.logMonoTime, now - 150_000_001), (source.logMonoTime, 0)):
        previous = fields[key]
        fields[key] = value
        assert not no_lead_decel(sm, controls, now)
        fields[key] = previous
  for obj, field, values in ((model.action, 'desiredAcceleration', [0., .1, float('nan'), -float('inf')]),
                             (plan, 'aTarget', [0., .1, float('nan'), -float('inf')]),
                             (model, 'leadsV3', [[], [None]]), (plan, 'hasLead', [True]),
                             (radar.leadOne, 'present', [True]), (radar.leadTwo, 'present', [True]),
                             (radar, 'mdMonoTime', [0, now - 150_000_001]), (plan, 'modelMonoTime', [0, now - 150_000_001])):
    previous = getattr(obj, field)
    for value in values:
      setattr(obj, field, value)
      assert not no_lead_decel(sm, controls, now)
    setattr(obj, field, previous)
  for name in vars(errors):
    setattr(errors, name, True)
    assert not no_lead_decel(sm, controls, now)
    setattr(errors, name, False)
  assert no_lead_decel(sm, controls, now)


def test_creep_steps_and_cap():
  ramp = Response()
  for i in range(301):
    ramp.observe_creep(-.2, 1_000_000_000 + i * 10_000_000)
    expected = min(.30, .05 * (i // 20))
    assert ramp.creep_extra == pytest.approx(expected)
    if i % 2 == 0:
      # The cap is relative to the physical target, before the brake map.
      mapped = Response().update(-.2 - expected, -.2, .38, -.2)
      assert ramp.update(-.2, -.2, .38, -.2) == pytest.approx(mapped)
      assert ramp.history[-1] == -.2 and ramp.bias == 0.
  ramp.observe_creep(-.15, 4_010_000_000)
  assert ramp.update(-.15, -.15, .38, -.2) == pytest.approx(Response().update(-.45, -.15, .38, -.2))
  assert ramp.update(-.65, -.65, .38, -.2) == pytest.approx(Response().update(-.65, -.65, .38, -.2))
  ramp.reset()
  assert ramp.creep_extra == 0.


def test_creep_changes_surface_demand_but_not_feedback_target():
  r = Response()
  for i in range(121):
    r.observe_creep(-.10, 1_000_000_000 + i * 10_000_000)
    if i % 2 == 0:
      command = r.update(-.10, -.10, .35, -.10)
  # Six steps move demand to .40, the peak of the surface at this speed.
  assert command == pytest.approx(-.40 - .605185185 - .12)
  assert r.bias == 0. and list(r.history) == [-.10] * 25


@pytest.mark.parametrize('gap', [-10_000_000, 0, 50_000_001, 1_000_000_000])
def test_creep_interruption(gap):
  r = Response()
  for i in range(21):
    r.observe_creep(-.2, 1_000_000_000 + i * 10_000_000)
  assert r.creep_extra == .05
  now = 1_200_000_000 + gap
  r.observe_creep(-.2, now)
  assert r.creep_extra == 0.
  for i in range(1, 21):
    r.observe_creep(-.2, now + i * 10_000_000)
  assert r.creep_extra == .05
  r.observe_creep(0., now + 210_000_000)
  r.observe_creep(-.2, now + 220_000_000)
  assert r.creep_extra == 0.
