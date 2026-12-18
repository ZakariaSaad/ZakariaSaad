import time
from unittest.mock import MagicMock

import pytest

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car.insight_gas_offset_drive import PREFERENCE, SESSION, set_drive_phase
from openpilot.system.manager import manager


@pytest.mark.parametrize(("explicit_offroad", "panda", "device", "retired"), [
  (True, "ready", "offroad", True),
  (True, "missing", "offroad", True),
  (True, "ready", "stale", False),
  (True, "ready", "invalid", False),
  (True, "ready", "onroad", False),
  (False, "ready", "offroad", False),
  (False, "missing", "offroad", False),
  (False, "ignition-off", "offroad", True),
])
def test_manager_restarts_with_a_saved_drive(tmp_path, monkeypatch, explicit_offroad, panda, device, retired):
  params = Params(str(tmp_path / "params"))
  params.put_bool(PREFERENCE, True, block=True)
  set_drive_phase(params, True)
  original = params.get(SESSION)
  params.put_bool("OffroadMode", explicit_offroad, block=True)
  params.put_bool("DoShutdown", True, block=True)  # finish after the first manager iteration

  # hardwared can publish started=False on initialization even mid-drive. Offroad Mode
  # explicitly holds it there. A missing Panda also slows hardwared's publication rate.
  sm = messaging.SubMaster(["deviceState", "pandaStates", "carParams"], poll="deviceState")
  tick = 0.75 if panda == "missing" else 0.5
  now = time.monotonic()
  for sample in range(3):
    t = now - (2 - sample) * tick
    ds = messaging.new_message("deviceState", valid=device != "invalid", logMonoTime=int(t * 1e9))
    ds.deviceState.started = device == "onroad"
    events = [ds]
    if panda != "missing":
      msg = messaging.new_message("pandaStates", 1, valid=True, logMonoTime=int(t * 1e9))
      msg.pandaStates[0].pandaType = "cuatro"
      msg.pandaStates[0].ignitionLine = panda == "ready"
      events.append(msg)
    sm.update_msgs(t, [e.as_reader() for e in events])
  if device == "stale":
    sm.update_msgs(now + 6., [])
  monkeypatch.setattr(sm, "update", lambda timeout: None)
  monkeypatch.setattr(manager.messaging, "SubMaster", lambda *args, **kwargs: sm)
  monkeypatch.setattr(manager.messaging, "PubMaster", MagicMock())
  monkeypatch.setattr(manager, "Params", lambda: params)
  monkeypatch.setattr(manager, "ensure_running", lambda *args, **kwargs: None)
  monkeypatch.setattr(manager, "atomic_write", MagicMock())
  monkeypatch.setattr(manager, "cloudlog", MagicMock())
  manager.manager_thread()

  assert params.get(SESSION) == (None if retired else original)
