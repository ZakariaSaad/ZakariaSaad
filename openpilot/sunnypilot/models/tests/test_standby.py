"""Exercise both selectors, the real manager transaction and startup with simulated hardware and transfers."""
import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from openpilot.common.params import Params, ParamKeyFlag
from openpilot.selfdrive.ui.sunnypilot.model_selection import ModelSelectionRequest
from openpilot.sunnypilot.models import helpers, manager, selection
from openpilot.sunnypilot.models.fetcher import ModelParser
from openpilot.sunnypilot.models.model_name import DEFAULT_MODEL_REF
from openpilot.sunnypilot.sunnylink.model_selection import apply_remote_model_settings

BIG, OTHER, SMALL = 'impala-v1.1', 'other-big', 'crumbly-cheddar'
QCOM, CHESTNUT = selection.SLOTS.values()
Runner = helpers.ModelManager.Runner


def row(ref, big=False):
  return {'ref': ref, 'index': 1, 'short_name': ref, 'display_name': ref, 'is_big': big, 'runner': 'tinygrad',
          'environment': 'release', 'generation': 12, 'minimum_selector_version': helpers.REQUIRED_JSON_VERSION,
          'models': [{'type': 'chunked', 'artifact': {'file_name': ref + '.pkl', 'download_uri': {
            'url': 'https://example.invalid/' + ref, 'sha256': hashlib.sha256(ref.encode()).hexdigest()}}}]}


@pytest.fixture
def device(tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path / 'params'))
  monkeypatch.setattr(helpers.Paths, 'model_root', lambda: str(tmp_path))
  monkeypatch.setattr(helpers, 'chestnut_present', lambda: True)
  monkeypatch.setattr(selection, 'require_offroad', Mock())
  p = Params()
  p.put_bool('IsOffroad', True, block=True)
  p.put_bool('IsEngaged', False, block=True)
  small = {'bundles': [row(DEFAULT_MODEL_REF), row(SMALL)]}
  big = {'bundles': [row(BIG, True), row(OTHER, True)]}
  p.put('ModelManager_ModelsCache', small, block=True)
  p.put('ModelManager_ModelsCache_Chestnut', big, block=True)

  m = manager.ModelManagerSP.__new__(manager.ModelManagerSP)
  m.params, m.chestnut_present, m.pm = p, True, Mock()
  m.source_models = {'qcom': ModelParser.parse_models(small), 'chestnut': ModelParser.parse_models(big)}
  m.available_models = m.source_models['chestnut']
  m.selected_bundle = m.active_bundle = None
  m._ensure_default_chestnut_model = Mock()
  m._download_start_times = {}
  m.transfers = []
  m.before_write = lambda ref: None

  async def transfer(url, path, artifact):
    ref = url.rsplit('/', 1)[1]
    m.transfers.append(ref)
    m.before_write(ref)
    Path(path).write_bytes(ref.encode())  # noqa: ASYNC240

  m._download_with_retries = transfer
  return m


def select(p, ref=BIG, remote=False):
  if remote:
    apply_remote_model_settings(p, {'ModelManager_DownloadRef': ref})
  else:
    req = ModelSelectionRequest(p, source='qcom' if ref == SMALL else 'chestnut', ref=ref, offroad=True)
    assert req.finished.wait(3) and req.error is None
  return selection.selection_status(p)['request_id']


@pytest.mark.parametrize('remote', [False, True])
def test_big_first_waits_for_standby(device, remote):
  p = device.params
  request = select(p, remote=remote)

  def delayed(ref):
    if ref == DEFAULT_MODEL_REF:
      assert selection.selection_status(p)['state'] == 'preparing'
      assert p.get(selection.REQUEST_KEY)['id'] == request
      assert p.get('ModelManager_DownloadRef') == BIG
      assert device.selected_bundle.status == helpers.ModelManager.DownloadStatus.downloading
      assert p.get(QCOM) is p.get(CHESTNUT) is None
      assert helpers.get_active_model_runner(p) == Runner.stock

  device.before_write = delayed
  device._process_selections()
  assert device.transfers == [BIG, DEFAULT_MODEL_REF]
  assert p.get(QCOM)['ref'] == DEFAULT_MODEL_REF and p.get(CHESTNUT)['ref'] == BIG
  assert selection.selection_status(p)['state'] == 'selected'
  assert p.get('ModelRunnerTypeCache') == Runner.tinygrad
  assert p.get(selection.REQUEST_KEY) is p.get('ModelManager_DownloadRef') is None


@pytest.mark.parametrize('event', ['failed', 'cancelled', 'reselected', 'restart', 'onroad'])
def test_interrupted_standby(device, event):
  p = device.params
  old = select(p)

  def interrupt(ref):
    if ref != DEFAULT_MODEL_REF:
      return
    if event == 'failed':
      raise OSError('standby unavailable')
    if event in ('cancelled', 'reselected'):
      selection.cancel_model_selection(p)
      if event == 'reselected':
        assert select(p, remote=True) != old
    if event == 'onroad':
      p.put_bool('IsOffroad', False, block=True)
      p.clear_all(ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION)
    if event == 'restart':
      raise SystemExit

  device.before_write = interrupt
  if event == 'restart':
    with pytest.raises(SystemExit):
      device._process_selections()
    p.clear_all(ParamKeyFlag.CLEAR_ON_MANAGER_START)
  else:
    device._process_selections()
  assert p.get(QCOM) is p.get(CHESTNUT) is None
  assert helpers.get_active_model_runner(p) == Runner.stock
  status = selection.selection_status(p)
  if event in ('failed', 'cancelled'):
    assert status['state'] == event
    assert not status['request_id']
    select(p)
  else:
    assert status['state'] in ('preparing', 'pending')
    assert status['request_id']
  p.put_bool('IsOffroad', True, block=True)
  device.before_write = lambda ref: None
  device._process_selections()
  assert device.transfers.count(BIG) == 1
  assert p.get(QCOM)['ref'] == DEFAULT_MODEL_REF and p.get(CHESTNUT)['ref'] == BIG


def test_reuse_explicit_standby_and_keep_last_pair_on_failure(device, monkeypatch):
  p = device.params
  select(p, SMALL)
  device._process_selections()
  saved = p.get(QCOM)
  assert p.get('ModelRunnerTypeCache') == Runner.stock  # empty big slot on Chestnut
  monkeypatch.setattr(manager, '_standby_ref', Mock(side_effect=AssertionError('replaced explicit choice')))
  select(p, remote=True)
  device._process_selections()
  assert device.transfers == [SMALL, BIG]
  assert p.get(QCOM) == saved and p.get(CHESTNUT)['ref'] == BIG
  before = [p.get(k) for k in selection.SELECTION_KEYS]
  select(p, OTHER)
  device.before_write = Mock(side_effect=OSError('bad transfer'))
  device._process_selections()
  assert selection.selection_status(p)['state'] == 'failed'
  assert [p.get(k) for k in selection.SELECTION_KEYS] == before


@pytest.mark.parametrize('damage', ['empty', 'missing', 'corrupt'])
def test_stale_cache_fallback_and_repair(device, tmp_path, monkeypatch, damage):
  p = device.params
  select(p, SMALL)
  device._process_selections()
  select(p)
  device._process_selections()
  path = tmp_path / (SMALL + '.pkl')
  if damage == 'empty':
    p.remove(QCOM)
  elif damage == 'missing':
    path.unlink()
  else:
    path.write_bytes(b'x' * path.stat().st_size)
  assert p.get('ModelRunnerTypeCache') == Runner.tinygrad
  p.put_bool('IsOffroad', False, block=True)
  assert helpers.get_active_model_runner(p) == Runner.stock
  assert p.get('ModelRunnerTypeCache') == Runner.stock
  device.transfers.clear()
  device._process_selections()
  assert not device.transfers
  p.put_bool('IsOffroad', True, block=True)
  device._process_selections()
  expected = DEFAULT_MODEL_REF if damage == 'empty' else SMALL
  assert device.transfers == [expected]
  assert p.get(QCOM)['ref'] == expected and p.get(CHESTNUT)['ref'] == BIG
  assert helpers.get_active_model_runner(p) == Runner.tinygrad
  monkeypatch.setattr(helpers, 'chestnut_present', lambda: False)
  assert helpers.get_active_model_runner(p) == Runner.tinygrad
  assert helpers.get_active_bundle(p).ref == expected


def test_stock_defaults_and_no_usable_model(device, monkeypatch):
  from openpilot.system.manager.process_config import managed_processes
  p = device.params
  for present in (False, True):
    monkeypatch.setattr(helpers, 'chestnut_present', lambda present=present: present)
    device._process_selections()
    assert helpers.get_active_model_runner(p) == Runner.stock
    assert not device.transfers

  monkeypatch.setattr(helpers, '_default_ready', Mock(side_effect=FileNotFoundError))
  p.put_bool('IsOffroad', False, block=True)
  assert not any(managed_processes[n].should_run(True, p, None) for n in ('modeld', 'modeld_tinygrad'))
  assert 'unavailable' in selection.selection_status(p)['message']


def test_transition_during_commit_rolls_back_both_slots(device, monkeypatch):
  p = device.params
  select(p)
  put = selection._put

  def switch_after_first_slot(params, key, value):
    put(params, key, value)
    if key == QCOM and value:
      p.put_bool('IsOffroad', False, block=True)
      p.clear_all(ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION)
      assert helpers.get_selected_bundle(p, 'qcom') is None
      assert helpers.get_active_model_runner(p) == Runner.stock

  monkeypatch.setattr(selection, '_put', switch_after_first_slot)
  device._process_selections()
  assert p.get(QCOM) is p.get(CHESTNUT) is None
  assert selection.selection_status(p)['state'] == 'pending'
  monkeypatch.setattr(selection, '_put', put)
  p.put_bool('IsOffroad', True, block=True)
  device._process_selections()
  assert p.get(CHESTNUT)['ref'] == BIG and p.get(QCOM)['ref'] == DEFAULT_MODEL_REF


def test_default_standby_failure_keeps_explicit_pair(device):
  p = device.params
  for ref in (SMALL, BIG):
    select(p, ref)
    device._process_selections()
  before = [p.get(k) for k in selection.SELECTION_KEYS]
  apply_remote_model_settings(p, {QCOM: {}})
  device.before_write = Mock(side_effect=OSError('standby failed'))
  device._process_selections()
  assert device.transfers[-1] == DEFAULT_MODEL_REF
  assert selection.selection_status(p)['state'] == 'failed'
  assert [p.get(k) for k in selection.SELECTION_KEYS] == before


def test_no_switch_during_drive_and_loader_rechecks_standby(device, tmp_path, monkeypatch):
  from openpilot.sunnypilot.modeld_v2 import modeld, warmup
  p = device.params
  select(p)
  device._process_selections()
  p.put('ModelRunnerTypeCache', Runner.stock, block=True)
  p.put_bool('IsOffroad', False, block=True)
  assert helpers.get_active_model_runner(p) == Runner.tinygrad
  (tmp_path / (DEFAULT_MODEL_REF + '.pkl')).write_bytes(b'damaged')
  assert helpers.get_active_model_runner(p) == Runner.tinygrad  # latched, no live runner swap
  monkeypatch.delenv('COMBINED_MODEL_PKL', raising=False)
  monkeypatch.setattr(modeld, 'setproctitle', Mock())
  monkeypatch.setattr(modeld, 'cloudlog', Mock())
  with pytest.raises(RuntimeError, match='standby failed'):
    modeld.main()
  assert not p.get_bool('ChestnutLoading') and not p.get_bool('ChestnutActive')
  p.put_bool('IsOffroad', True, block=True)
  assert helpers.get_active_model_runner(p) == Runner.stock
  monkeypatch.setattr(warmup, 'read_parts', Mock(side_effect=AssertionError('read corrupt standby')))
  monkeypatch.setattr(warmup.time, 'sleep', Mock(side_effect=SystemExit))
  with pytest.raises(SystemExit):
    warmup.main()


@pytest.mark.parametrize('damage', ['hash', 'selector', 'empty'])
def test_invalid_standby_cannot_commit_big(device, damage):
  p = device.params
  standby = device.source_models['qcom'][0]
  if damage == 'hash':
    standby.models[0].artifact.downloadUri.sha256 = '0' * 64
  elif damage == 'selector':
    standby.minimumSelectorVersion += 1
  else:
    standby.models = []
  select(p)
  device._process_selections()
  assert p.get(QCOM) is p.get(CHESTNUT) is None
  assert selection.selection_status(p)['state'] == 'failed'
  assert p.get('ModelRunnerTypeCache') == Runner.stock


def test_offroad_snapshot_expires_before_standby(device):
  p = device.params
  select(p)

  def expire(ref):
    if ref == BIG:
      selection.require_offroad.side_effect = selection.ModelSelectionError('no fresh off-road snapshot')

  device.before_write = expire
  device._process_selections()
  assert device.transfers == [BIG]
  assert selection.selection_status(p)['state'] == 'pending'
  assert p.get(QCOM) is p.get(CHESTNUT) is None
  selection.require_offroad.side_effect = None
  device._process_selections()
  assert device.transfers == [BIG, DEFAULT_MODEL_REF]
  assert selection.selection_status(p)['state'] == 'selected'
