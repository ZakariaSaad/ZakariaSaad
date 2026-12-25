import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.selfdrive.car.insight_brake_logs import process, samples
from openpilot.sunnypilot.selfdrive.car.insight_brake_shadow import MAX_AGE, MEMORY, Model, Observer, Sample, cell


def point(i, **kwargs):
  t = i / 50
  v = 1.16 - .2 * t
  return Sample(t, v, v, -.2, .01, -.34, -.8, -30000, True, False, True, True, True, True, -.3)._replace(**kwargs)


def test_delayed_motion_and_event_voting():
  out = []
  m = Model()
  m.start_drive()
  obs = Observer(m, out.append)
  for i in range(32):
    obs.observe(point(i))
  assert obs.pending and not out
  for i in range(32, 115):
    obs.observe(point(i, br=i != 53))
  assert out and all(p["weight"] == 0 and p["measured"] == pytest.approx(-.2) for p in out)
  assert out[0]["tracking_error"] == pytest.approx(.1)
  assert not m.cells
  for i in range(115, 180):
    obs.observe(point(i, br=False))
  assert obs.counts["events"] == 1
  assert all(len(v) == 1 for v in m.cells.values())
  # A later event can use the completed event. The original command never changes.
  for i in range(80):
    obs.observe(point(i, t=(i+180)/50))
  obs.finish()
  assert obs.counts["events"] == 2
  assert out[-1]["predicted"] > out[-1]["baseline"]
  assert all(p["command"] == -.8 and p["request"] == -.34 for p in out)


@pytest.mark.parametrize("changes", [
  {"cmd": -3.5}, {"cmd": .1}, {"plan": 0.}, {"plan": math.nan}, {"cc": 0.}, {"gas": -128}, {"gas": 0},
  {"valid": False}, {"active": False}, {"pid": False}, {"rel": False}, {"br": False}, {"st": True},
  {"v": .2, "raw": .2}, {"raw": 0.}, {"v": 3., "raw": 3.}, {"pitch": .05}, {"a": -3.}, {"t": math.inf},
])
def test_exclusions(changes):
  obs = Observer(Model())
  for i in range(100):
    obs.observe(point(i, **changes))
  obs.finish()
  assert not obs.model.cells and not obs.counts["scored"]


def test_interruptions_and_transients():
  for change in ({"valid": False}, {"raw": 0.}, {"br": False}, {"pitch": .019}, {"cmd": -1.3}, {"t": 3.}):
    obs = Observer(Model())
    for i in range(35):
      obs.observe(point(i, **(change if i == 23 else {})))
    obs.finish()
    assert not obs.counts["scored"]
    assert obs.counts["interrupted"] or obs.counts["transition"]


def test_memory_support_outliers_age_and_fade():
  m = Model()
  for _ in range(4):
    m.start_drive()
    for _ in range(10):
      for speed in (1., 2., 2.4, 2.65):
        m.update(cell(speed, .8), [.2])
  key = cell(1., .8)
  before = m.predict(1., -.8)
  assert len(m.cells[key]) == MEMORY and before.events == MEMORY and before.drives == 4
  assert 0 < m.predict(2.4, -.8).weight < before.weight < 1
  assert m.predict(2.65, -.8).weight == 0
  m.update(key, [1000.])
  assert m.cells[key][-1][1] == 1.
  assert m.predict(1., -.8).weight < before.weight
  assert Model.load(json.loads(json.dumps(m.dump()))).predict(1., -.8) == m.predict(1., -.8)
  for _ in range(MAX_AGE):
    m.start_drive()
  assert m.predict(1., -.8).weight == 0
  with pytest.raises(ValueError):
    Model.load(dict(m.dump(), cells={key: [[m.drive, math.nan]]}))


def frames(i):
  t = i / 50
  p = point(i)
  wire = bytes.fromhex("8ad000f614000000")
  return [(t, "authority", True), (t, "moving", True), (t, "plan", p.plan), (t, "control", (p.cc, p.pitch, True, True, True)),
          (t, "state", (p.v, p.raw, p.a, True)), (t+.001, "send", wire), (t+.004, "echo", wire)]


def test_echo_and_freshness_required():
  rows = frames(0)
  s, = samples(rows)
  assert s.valid and s.br and s.rel and not s.st and s.cmd == -.8 and s.gas == -30000
  assert not next(samples(rows[:-1])).valid
  assert not next(samples(rows[:-1] + [(.005, "echo", bytes(8))])).valid
  assert not next(samples(rows[:-1] + [(.024, "echo", rows[-1][-1])])).valid
  assert not next(samples(rows[1:])).valid
  assert not next(samples(rows[:5] + frames(100)[5:])).valid
  assert not next(samples(rows[:4] + [(0, "moving", False)] + rows[4:])).valid
  assert not next(samples(rows[:5] + [(0, "authority", False)] + rows[5:])).valid


def test_worker_resume_scope_and_recovery(tmp_path):
  path = tmp_path / "state.json"
  route, commit = "abcdef12--0123456789", "f"*40
  folder = tmp_path / (route + "--0")
  folder.mkdir()
  (folder / "rlog.zst").touch()
  lock = folder / "rlog.lock"
  lock.touch()
  calls = []

  def read(p, build, verified):
    calls.append((p, build, verified))
    return [row for i in range(90) for row in frames(i)]

  def run(offroad=True, build=commit):
    process(tmp_path, route, build, path, lambda: offroad, reader=read)

  run()
  lock.unlink()
  run(False)
  assert not calls and not path.exists()
  run()
  checkpoint = path.read_bytes()
  state = json.loads(checkpoint)
  assert state["counts"]["events"] == 1 and state["recent"] and state["model"]["cells"]
  assert all(c["events"] == c["drives"] == 1 for c in state["grid"].values())
  run()
  assert path.read_bytes() == checkpoint and len(calls) == 1
  run(build="b"*40)
  assert len(calls) == 2 and json.loads(path.read_bytes())["model"]["drive"] == 1
  path.write_text("{")
  run()
  assert path.read_bytes() == checkpoint
  path.write_text(json.dumps(dict(state, segment="0")))
  run()
  assert path.read_bytes() == checkpoint


def test_interrupted_read_and_missing_segments(tmp_path):
  path = tmp_path / "state.json"
  route, commit = "abcdef12--0123456789", "f"*40
  for n in (0, 2):
    folder = tmp_path / f"{route}--{n}"
    folder.mkdir()
    (folder / "rlog.zst").touch()

  def read(*_):
    return [row for i in range(90) for row in frames(i)]

  phases = iter([True, True, False])
  process(tmp_path, route, commit, path, lambda: next(phases), reader=read)
  assert not path.exists()
  process(tmp_path, route, commit, path, lambda: True, reader=read)
  state = json.loads(path.read_bytes())
  assert state["segment"] == 2 and state["counts"]["missing_segments"] == 1 and state["counts"]["events"] == 2


def test_later_drive_sees_earlier_drive():
  m = Model()
  for drive in (1, 2):
    m.start_drive()
    out = []
    obs = Observer(m, out.append)
    for i in range(100):
      obs.observe(point(i))
    obs.finish()
    assert all(row["drives"] == drive - 1 for row in out)
    if drive == 2:
      assert all(row["weight"] > 0 for row in out)
    m = Model.load(json.loads(json.dumps(m.dump())))


def test_offroad_only_registration():
  config = Path(__file__).resolve().parents[4] / "system/manager/process_config.py"
  tree = ast.parse(config.read_text())
  gate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "insight_offroad")
  env = {"Params": object, "car": SimpleNamespace(CarParams=object)}
  exec(compile(ast.Module(body=[gate], type_ignores=[]), str(config), "exec"), env)
  cp = SimpleNamespace(carFingerprint="HONDA_INSIGHT", openpilotLongitudinalControl=True)
  assert env["insight_offroad"](False, None, cp)
  assert not env["insight_offroad"](True, None, cp)
  cp.openpilotLongitudinalControl = False
  assert not env["insight_offroad"](False, None, cp)
  cp.carFingerprint, cp.openpilotLongitudinalControl = "OTHER", True
  assert not env["insight_offroad"](False, None, cp)
