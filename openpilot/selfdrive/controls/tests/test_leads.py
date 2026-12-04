from types import SimpleNamespace
from unittest.mock import Mock

from opendbc.car import structs
from openpilot.cereal import custom
from openpilot.common.test import OpenpilotTestCase
import openpilot.cereal.messaging as messaging

from opendbc.car.toyota.values import CAR as TOYOTA
from openpilot.selfdrive.car.card import Car
from openpilot.selfdrive.controls.radard import RadarD
from openpilot.selfdrive.test.process_replay import replay_process_with_name


def test_ordinary_radar_keeps_track_updates_and_vision_fallback():
  sm = messaging.SubMaster(['carState', 'modelV2'])
  sm.seen['modelV2'] = True
  sm.data['carState'] = structs.CarState(vEgo=10.)
  model = messaging.new_message('modelV2').modelV2
  for lead in model.init('leadsV3', 2):
    lead.x, lead.y, lead.v, lead.a, lead.prob = [21.52], [0.], [10.], [0.], .95
    lead.xStd = lead.yStd = lead.vStd = [1.]
  sm.data['modelV2'] = model
  radar = RadarD(structs.CarParams(brand='toyota'), custom.CarParamsSP())
  points = structs.RadarData(points=[{'trackId': 7, 'dRel': 20., 'yRel': 0., 'vRel': 0.}])
  for frame in (1, 2):
    sm.recv_frame['carState'] = frame
    radar.update(sm, points)
  assert radar.kalman_params.A[0][1] == .05
  assert radar.tracks[7].cnt == 2
  for lead in (radar.radar_state.leadOne, radar.radar_state.leadTwo):
    assert lead.present and lead.radar and lead.radarTrackId == 7
    assert not lead.deprecated.fcw
  radar.update(sm, structs.RadarData())
  for lead in (radar.radar_state.leadOne, radar.radar_state.leadTwo):
    assert lead.present and not lead.radar and lead.radarTrackId == -1


def test_card_publishes_ordinary_radar_tracks():
  card = Car.__new__(Car)
  card.sm = SimpleNamespace(frame=1, all_checks=lambda _: True)
  card.pm = Mock()
  card.rk = SimpleNamespace(remaining=0.)
  card.last_actuators_output = structs.CarControl.Actuators()
  card.can_rcv_cum_timeout_counter = 0
  points = structs.RadarData(points=[{'trackId': 55, 'dRel': 66.}])
  card.state_publish(structs.CarState(canValid=True), custom.CarStateSP(), points)
  sent = dict(call.args for call in card.pm.send.call_args_list)
  assert list(sent) == ['carOutput', 'carStateSP', 'carState', 'radarTracks']
  assert sent['radarTracks'].valid and sent['radarTracks'].radarTracks.points[0].trackId == 55
  assert sent['carStateSP'].carStateSP.radarTracksMonoTime == 0
  assert not sent['carStateSP'].carStateSP.radarPointStatus


class TestLeads(OpenpilotTestCase):
  def test_radar_fault(self):
    # if there's no radar-related can traffic, radard should either not respond or respond with an error
    # this is tightly coupled with underlying car radar_interface implementation, but it's a good sanity check
    def single_iter_pkg():
      # single iter package, with meaningless cans and empty carState/modelV2
      msgs = []
      for _ in range(500):
        can = messaging.new_message("can", 1)
        cs = messaging.new_message("carState")
        cp = messaging.new_message("carParams")
        msgs.append(can.as_reader())
        msgs.append(cs.as_reader())
        msgs.append(cp.as_reader())
      model = messaging.new_message("modelV2")
      msgs.append(model.as_reader())

      return msgs

    msgs = [m for _ in range(3) for m in single_iter_pkg()]
    out = replay_process_with_name("card", msgs, fingerprint=TOYOTA.TOYOTA_COROLLA_TSS2)
    states = [m for m in out if m.which() == "radarTracks"]
    failures = [not state.valid for state in states]

    assert len(states) == 0 or all(failures)
