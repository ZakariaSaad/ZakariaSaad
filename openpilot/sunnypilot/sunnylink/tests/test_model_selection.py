"""Existing SunnyLink wire operations reach the real off-road selection queue."""
import base64
import copy
import gzip
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openpilot.common.params import Params
from openpilot.sunnypilot.models import helpers, selection
from openpilot.sunnypilot.models.tests.bundles import installed_bundle
from openpilot.sunnypilot.models.fetcher import ModelFetcher, get_cached_bundles
from openpilot.sunnypilot.models.upstream_chestnut import OPTIONAL_MODELS
from openpilot.sunnypilot.sunnylink import model_selection as bridge


def catalog_bundle(ref, *, big=True):
  return {'index': 1, 'short_name': ref, 'display_name': ref, 'ref': ref,
          'generation': 10, 'environment': 'AMD' if big else 'QCOM', 'runner': 'tinygrad',
          'minimum_selector_version': 21, 'is_20hz': False, 'is_big': big, 'models': []}


OPTIONAL_CHESTNUT_NAMES = {'Warthog', 'Fairy Tale 2'}



@pytest.fixture
def params(tmp_path, monkeypatch):
  monkeypatch.setenv('PARAMS_ROOT', str(tmp_path / 'params'))
  native = Params()
  native.put_bool('IsOffroad', True, block=True)
  native.put_bool('IsEngaged', False, block=True)
  initial = {'ModelManager_ActiveJson': {'qcom': ModelFetcher.MODEL_URL, 'chestnut': ModelFetcher.MODEL_URL_CHESTNUT},
             'ModelManager_ModelsCache': {'bundles': [catalog_bundle('ordinary-small', big=False)]},
             'ModelManager_ModelsCache_Chestnut': {'bundles': [catalog_bundle('ordinary-big')]},
             'ModelManager_ActiveBundle': {'ref': 'ordinary-small'},
             'ModelManager_ActiveBundleChestnut': {'ref': 'ordinary-big'}, 'ModelRunnerTypeCache': 1}
  for key, value in initial.items():
    native.put(key, value, block=True)
  return native


@pytest.fixture
def offroad():
  with patch.object(selection, 'require_offroad') as guard:
    yield guard


@pytest.fixture
def rpc_device(params, monkeypatch):
  from openpilot.sunnypilot.sunnylink.athena import sunnylinkd
  monkeypatch.setattr(sunnylinkd, 'params', params)
  return SimpleNamespace(params=params, rpc=sunnylinkd)


def wire(value):
  return base64.b64encode((value if isinstance(value, str) else json.dumps(value)).encode()).decode()


def rpc_value(response, key):
  return base64.b64decode(response[key]).decode()


def test_actual_rpc_catalog_active_and_schema_status_are_consistent(rpc_device):
  p, rpc = rpc_device.params, rpc_device.rpc
  before = {key: p.get(key) for key in ('ModelManager_ActiveJson', 'ModelManager_ModelsCache_Chestnut', 'ModelManager_ActiveBundleChestnut')}
  response = rpc.getParams(list(before))
  assert json.loads(rpc_value(response, 'ModelManager_ActiveJson'))['chestnut'] == ''
  catalog = json.loads(rpc_value(response, 'ModelManager_ModelsCache_Chestnut'))
  assert [item['ref'] for item in catalog['bundles'] if item['display_name'] not in OPTIONAL_CHESTNUT_NAMES] == ['ordinary-big']
  assert sorted(item['display_name'] for item in catalog['bundles'] if item['display_name'] in OPTIONAL_CHESTNUT_NAMES) == sorted(OPTIONAL_CHESTNUT_NAMES)
  assert json.loads(rpc_value(response, 'ModelManager_ActiveBundleChestnut'))['ref'] == 'ordinary-big'
  assert bridge.STATUS_KEY in response and bridge.REVISION_KEY in response
  schema = json.loads(gzip.decompress(base64.b64decode(rpc.getParamsMetadata())))
  panel = next(panel for panel in schema['panels'] if panel['id'] == 'models')
  section = next(section for section in panel['sections'] if section['id'] == 'model_selection')
  assert {item['key'] for item in section['items']} == {bridge.STATUS_KEY}
  assert before == {key: p.get(key) for key in before}


@pytest.mark.parametrize('model', OPTIONAL_MODELS, ids=lambda model: model.name)
def test_optional_chestnut_models_use_manager_and_sunnylink(rpc_device, offroad, model):
  p, rpc = rpc_device.params, rpc_device.rpc
  fetcher = ModelFetcher(p)
  assert p.get('ModelManager_ActiveJson')['chestnut'] == ModelFetcher.MODEL_URL_CHESTNUT
  upstream = {'bundles': [catalog_bundle('future-official-big')]}
  with patch('openpilot.sunnypilot.models.fetcher.requests.get') as fetch:
    fetch.return_value.status_code = 200
    fetch.return_value.json.return_value = copy.deepcopy(upstream)
    fresh = fetcher.get_bundles_for_source('chestnut')
    warm = fetcher.get_bundles_for_source('chestnut')
    fetch.assert_called_once_with(ModelFetcher.MODEL_URL_CHESTNUT, timeout=10)
  p.put('ModelManager_LastSyncTime_Chestnut', 0, block=True)
  with patch.object(fetcher, '_fetch_and_cache_models', return_value=None):
    expired = fetcher.get_bundles_for_source('chestnut')
  response = rpc.getParams(['ModelManager_ModelsCache_Chestnut'])
  published = json.loads(rpc_value(response, 'ModelManager_ModelsCache_Chestnut'))['bundles']
  entry, = [row for row in published if row['display_name'] == model.name]
  for bundles in (fresh, warm, expired, get_cached_bundles(p, 'chestnut')):
    assert any(bundle.ref == 'future-official-big' for bundle in bundles)
    ordinary, = [bundle for bundle in bundles if bundle.displayName == model.name]
    assert ordinary.ref == entry['ref'] == model.ref
    assert ordinary.models[0].artifact.downloadUri.sha256 == model.sha256
  assert p.get('ModelManager_ModelsCache_Chestnut') == upstream
  assert {bundle.ref for bundle in get_cached_bundles(p, 'qcom')} == {'ordinary-small'}

  previous = {key: p.get(key) for key in selection.SELECTION_KEYS}
  rpc.saveParams({'ModelManager_DownloadRef': wire(entry['ref'])})
  request = p.get(selection.REQUEST_KEY)
  assert (request['source'], request['ref']) == ('chestnut', entry['ref'])
  assert {key: p.get(key) for key in previous} == previous


@pytest.mark.parametrize('model', OPTIONAL_MODELS, ids=lambda model: model.name)
@pytest.mark.parametrize('identity', ['ref', 'sha256', 'display_name'])
def test_future_official_chestnut_entry_wins(params, model, identity):
  official = catalog_bundle(model.source_commit if identity == 'ref' else 'official-ref')
  official['display_name'] = model.name if identity == 'display_name' else 'Renamed official model'
  digest = model.sha256 if identity == 'sha256' else '0' * 64
  official['models'] = [{'type': 'chunked', 'artifact': {'file_name': 'official.pkl',
                         'download_uri': {'url': 'https://example.test/official.pkl', 'sha256': digest}}}]
  cache = {'bundles': [catalog_bundle('existing-big'), official]}
  params.put('ModelManager_ModelsCache_Chestnut', cache, block=True)
  bundles = get_cached_bundles(params, 'chestnut')
  expected = (OPTIONAL_CHESTNUT_NAMES - {model.name}) | {'existing-big', official['display_name']}
  assert len(bundles) == len(expected)
  assert {bundle.displayName for bundle in bundles} == expected
  projected = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', json.dumps(cache).encode()))['bundles']
  assert [item for item in projected if item['display_name'] == official['display_name']] == [official]
  assert len(projected) == len(bundles)


@pytest.mark.parametrize('model', OPTIONAL_MODELS, ids=lambda model: model.name)
@pytest.mark.parametrize('recompiled', [False, True])
def test_raw_upstream_pickle_cannot_replace_runnable_model(params, model, recompiled):
  earlier = {**catalog_bundle('fairy-v1'), 'display_name': 'Fairy Tale Model v1.1 (November 20, 2026)'}
  rows = [earlier]
  candidates = [('raw', model.raw_sha256)]
  if recompiled:
    candidates.append(('plain', model.sha256))
  for ref, digest in candidates:
    row = catalog_bundle(ref)
    row['models'] = [{'type': 'chunked', 'artifact': {'file_name': ref + '.pkl', 'download_uri': {'url': 'https://example.test/' + ref, 'sha256': digest}}}]
    rows.append(row)
  source = {'bundles': rows}
  params.put('ModelManager_ModelsCache_Chestnut', source, block=True)
  cached = get_cached_bundles(params, 'chestnut')
  projected = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', json.dumps(source).encode()))['bundles']
  winner = 'plain' if recompiled else model.ref
  expected = {earlier['ref'], winner} | {other.ref for other in OPTIONAL_MODELS if other != model}
  assert {row.ref for row in cached} == expected and len(cached) == len(expected)
  assert {row['ref'] for row in projected} == expected and len(projected) == len(expected)
  assert next(row for row in cached if row.ref == winner).models[0].artifact.downloadUri.sha256 == model.sha256


@pytest.mark.parametrize('in_use', ['active', 'pending'])
def test_catalog_refresh_keeps_selected_or_downloading_pinned_file(params, offroad, in_use):
  model = next(model for model in OPTIONAL_MODELS if model.name == 'Fairy Tale 2')
  if in_use == 'active':
    params.put('ModelManager_ActiveBundleChestnut', {'ref': model.ref}, block=True)
  else:
    bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': model.ref})
  before = {key: params.get(key) for key in (*selection.SELECTION_KEYS, selection.REQUEST_KEY, 'ModelManager_DownloadRef')}
  official = {**catalog_bundle('different-official-ref'), 'display_name': 'Fairy Tale Model v2 (December 10, 2026)'}
  earlier = {**catalog_bundle('earlier-version'), 'display_name': 'Fairy Tale Model v1.1 (November 20, 2026)'}
  source = {'bundles': [earlier, official]}
  params.put('ModelManager_ModelsCache_Chestnut', source, block=True)
  cached = get_cached_bundles(params, 'chestnut')
  pinned, = [row for row in cached if row.ref == model.ref]
  assert pinned.models[0].artifact.downloadUri.sha256 == model.sha256
  assert any(row.ref == earlier['ref'] for row in cached)
  response = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', json.dumps(source).encode()))
  assert {row.ref for row in cached} == {row['ref'] for row in response['bundles']}
  assert official['ref'] not in {row.ref for row in cached}
  for key in (*selection.SELECTION_KEYS, selection.REQUEST_KEY, 'ModelManager_DownloadRef'):
    assert params.get(key) == before.get(key)


def test_rpc_download_waits_for_offroad_and_rejects_stale_completion(rpc_device, offroad, tmp_path, monkeypatch):
  p, rpc = rpc_device.params, rpc_device.rpc
  first, later = OPTIONAL_MODELS
  monkeypatch.setattr(helpers.Paths, 'model_root', lambda: str(tmp_path))
  monkeypatch.setattr(helpers, 'chestnut_present', lambda: True)
  p.put(selection.SLOTS['qcom'], installed_bundle(tmp_path, 'ordinary-small'), block=True)
  big = installed_bundle(tmp_path, later.ref)
  previous = {key: p.get(key) for key in selection.SELECTION_KEYS}
  rpc.saveParams({'ModelManager_DownloadRef': wire(first.ref)})
  current = selection.selection_status(p)['revision']
  rpc.saveParams({'ModelManager_DownloadRef': wire(later.ref), bridge.REVISION_KEY: wire(current)})
  with pytest.raises(selection.ModelSelectionError, match="changed"):
    rpc.saveParams({'ModelManager_DownloadRef': wire(''), bridge.REVISION_KEY: wire(current)})
  pending = selection.selection_status(p)['request_id']
  assert not selection.complete_ordinary_selection(p, 'chestnut', {'ref': first.ref}, first.ref, request_id=current)
  p.put_bool('IsOffroad', False, block=True)
  assert not selection.complete_ordinary_selection(p, 'chestnut', big, later.ref, request_id=pending)
  assert previous == {key: p.get(key) for key in selection.SELECTION_KEYS}
  p.put_bool('IsOffroad', True, block=True)
  assert selection.complete_ordinary_selection(p, 'chestnut', big, later.ref, request_id=pending)
  assert p.get(selection.SLOTS['chestnut']) == big
  assert p.get(selection.SLOTS['qcom']) == previous[selection.SLOTS['qcom']]
  assert p.get('ModelRunnerTypeCache') == helpers.ModelManager.Runner.tinygrad


def test_rpc_default_requires_preparation_and_preserves_other_slot(rpc_device, offroad):
  p, rpc = rpc_device.params, rpc_device.rpc
  big = selection.SLOTS['chestnut']
  rpc.saveParams({big: wire({})})
  with patch.object(selection, '_default_ready', side_effect=ValueError('missing')):
    assert selection.process_pending_selection(p)
  assert p.get(big) == {'ref': 'ordinary-big'}
  assert p.get(selection.STATE_KEY)['state'] == 'failed'
  rpc.saveParams({big: wire({})})
  with patch.object(selection, '_default_ready') as ready:
    assert selection.process_pending_selection(p)
  ready.assert_called_once_with('chestnut')
  assert p.get(big) is None
  assert p.get(selection.SLOTS['qcom']) == {'ref': 'ordinary-small'}


@pytest.mark.parametrize('ref', ['navigation:big-nav-v2', 'navigation:big-nav-v2-map-fp32'])
def test_obsolete_bundles_cannot_return_through_rollback_or_catalog(rpc_device, offroad, ref):
  p, rpc = rpc_device.params, rpc_device.rpc
  big = selection.SLOTS['chestnut']
  p.put(selection.REQUEST_KEY, {'phase': 'committing', 'previous': {big: {'ref': ref}}, 'id': 'interrupted', 'ref': ref}, block=True)
  p.put('ModelManager_DownloadRef', ref, block=True)
  selection._recover_or_migrate(p)
  assert all(p.get(key) is None for key in (selection.REQUEST_KEY, big, 'ModelRunnerTypeCache', 'ModelManager_DownloadRef'))
  cache = 'ModelManager_ModelsCache_Chestnut'
  p.put(cache, {'bundles': [catalog_bundle(ref), catalog_bundle('retained')]}, block=True)
  assert ref not in {row.ref for row in get_cached_bundles(p, 'chestnut')}
  assert ref not in {row['ref'] for row in json.loads(rpc_value(rpc.getParams([cache]), cache))['bundles']}
  with pytest.raises(selection.ModelSelectionError):
    rpc.saveParams({big: wire({'ref': ref})})
  assert not bridge.model_restore_settings(p, {big: wire({'ref': ref})})
  assert p.get(selection.REQUEST_KEY) is None


def test_rpc_guard_fails_closed(rpc_device):
  p, rpc = rpc_device.params, rpc_device.rpc
  p.put_bool('IsEngaged', True, block=True)
  with pytest.raises(selection.ModelSelectionError, match="IsEngaged"):
    rpc.saveParams({'ModelManager_DownloadRef': wire('ordinary-big')})
  assert p.get(selection.REQUEST_KEY) is None
