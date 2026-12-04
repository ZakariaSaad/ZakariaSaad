"""Existing SunnyLink wire operations reach the real off-road selection queue."""
import base64
import copy
import gzip
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openpilot.selfdrive.navigation.errors import NavigationModelDisabled
from openpilot.selfdrive.navigation.tests.test_activation import ParamsStub
from openpilot.common.params import Params
from openpilot.sunnypilot.models import selection
from openpilot.sunnypilot.models.fetcher import ModelFetcher, get_cached_bundles
from openpilot.sunnypilot.models.navigation_bundle import is_navigation_selected, navigation_bundle
from openpilot.sunnypilot.models.upstream_chestnut import OPTIONAL_MODELS
from openpilot.sunnypilot.sunnylink import model_selection as bridge


def catalog_bundle(ref, *, big=True):
  return {'index': 1, 'short_name': ref, 'display_name': ref, 'ref': ref,
          'generation': 10, 'environment': 'AMD' if big else 'QCOM', 'runner': 'tinygrad',
          'minimum_selector_version': 21, 'is_20hz': False, 'is_big': big, 'models': []}


OPTIONAL_CHESTNUT_NAMES = {'Warthog', 'Fairy Tale 2'}


@pytest.fixture
def params():
  return ParamsStub(IsOffroad=True, IsEngaged=False, NavigationEnabled=True,
                    NavigationModelCandidate=bridge.MODEL_ID, NavigationModelDrivingEnabled=False,
                    NavigationModelManifest='/data/navigation-models/corrected/manifest.json',
                    ModelManager_ActiveJson={'qcom': 'https://example.test/small.json', 'chestnut': 'https://example.test/v28.json'},
                    ModelManager_ModelsCache={'bundles': [catalog_bundle('ordinary-small', big=False)]},
                    ModelManager_ModelsCache_Chestnut={'bundles': [catalog_bundle('ordinary-big')]},
                    ModelManager_ActiveBundle={'ref': 'ordinary-small'},
                    ModelManager_ActiveBundleChestnut={'ref': 'ordinary-big'}, ModelRunnerTypeCache=1)


@pytest.fixture
def offroad():
  with patch.object(selection, 'require_offroad') as guard:
    yield guard


def test_device_catalog_projection_preserves_upstream_bytes_and_has_no_fake_runtime(params):
  before = copy.deepcopy(params.values)
  raw = json.dumps(params.get('ModelManager_ModelsCache_Chestnut')).encode()
  with patch.object(bridge, 'ARTIFACT') as artifact:
    artifact.is_file.return_value = True
    projected = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', raw))
  assert projected['bundles'][0] == before['ModelManager_ModelsCache_Chestnut']['bundles'][0]
  nav = projected['bundles'][-1]
  assert nav['ref'] == bridge.NAV_REF and nav['artifact_sha256'] == bridge.ARTIFACT_SHA256
  assert nav['models'] == [] and 'generation' not in nav and nav['download_available']
  assert nav['release_assets'] == [
    {'url': bridge.MODEL_URL, 'sha256': bridge.ARTIFACT_SHA256, 'size': 810439301},
    {'url': bridge.SIDECAR_URL, 'sha256': 'ebe109ce6352e8d144b60b623c047320b923d6493921f860e48f0efd32a291de', 'size': 3279412},
  ]
  assert nav['runtime'] == 'native-navigation' and 'installed local' in nav['display_name']
  projected_urls = json.loads(bridge.project_get_param(params, 'ModelManager_ActiveJson', json.dumps(before['ModelManager_ActiveJson']).encode()))
  assert projected_urls == {'qcom': before['ModelManager_ActiveJson']['qcom'], 'chestnut': ''}
  assert params.values == before


def test_missing_binary_is_advertised_as_downloadable_without_ordinary_model_parts():
  with patch.object(bridge, 'ARTIFACT') as artifact:
    artifact.is_file.return_value = False
    entry = bridge.local_bundle()
  assert 'downloadable' in entry['display_name']
  assert entry['download_available'] is True and entry['models'] == []
  assert entry['overrides']['folder'] == 'Navigation models'


def test_retired_and_duplicate_navigation_entries_removed_only_from_response(params):
  old = catalog_bundle('navigation:big-nav-v2')
  raw = json.dumps({'bundles': [old, bridge.local_bundle(), catalog_bundle('ordinary-big')]}).encode()
  response = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', raw))
  assert [row['ref'] for row in response['bundles'] if row['display_name'] not in OPTIONAL_CHESTNUT_NAMES] == ['ordinary-big', bridge.NAV_REF]
  assert json.loads(raw)['bundles'][0] == old


def test_active_slot_is_not_projected_from_stale_legacy_activation(params):
  ordinary = json.dumps(params.get('ModelManager_ActiveBundleChestnut')).encode()
  for enabled in (False, True):
    params.put_bool('NavigationModelDrivingEnabled', enabled)
    assert bridge.project_get_param(params, 'ModelManager_ActiveBundleChestnut', ordinary) == ordinary
  params.put('ModelManager_ActiveBundleChestnut', navigation_bundle())
  canonical = json.dumps(params.get('ModelManager_ActiveBundleChestnut')).encode()
  assert bridge.project_get_param(params, 'ModelManager_ActiveBundleChestnut', canonical) == canonical
  assert json.loads(canonical)['ref'] == bridge.NAV_REF


def test_current_frontend_nav_ref_enters_shared_pending_queue(params, offroad):
  before = copy.deepcopy(params.values)
  remaining = bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': bridge.NAV_REF, 'UnrelatedSetting': 3})
  assert remaining == {'UnrelatedSetting': 3}
  request = params.get(selection.REQUEST_KEY)
  assert request['ref'] == bridge.NAV_REF and request['origin'] == 'sunnylink'
  assert selection.selection_status(params)['state'] == 'pending'
  assert not params.get_bool('NavigationModelDrivingEnabled')
  for key in ('NavigationModelManifest', 'ModelManager_ActiveBundle', 'ModelManager_ActiveBundleChestnut'):
    assert params.get(key) == before[key]
  assert offroad.call_count == 2
  assert bridge.project_get_param(params, bridge.STATUS_KEY, None).startswith(b'Pending:')


def test_frontend_default_selection_replaces_bigv2_only_when_ready(params, offroad):
  params.put('ModelManager_ActiveBundleChestnut', navigation_bundle())
  fallback = copy.deepcopy(params.get('ModelManager_ActiveBundle'))
  bridge.apply_remote_model_settings(params, {'ModelManager_ActiveBundleChestnut': '{}'})
  assert is_navigation_selected(params)
  with patch.object(selection, '_default_ready'):
    selection.process_pending_selection(params)
  assert not params.get_bool('NavigationModelDrivingEnabled')
  assert params.get('ModelManager_ActiveBundleChestnut') is None
  assert params.get('ModelManager_ActiveBundle') == fallback
  assert params.get_bool('NavigationEnabled')


def test_ordinary_ref_completion_uses_shared_switch_and_preserves_map_and_small(params, offroad):
  params.put('ModelManager_ActiveBundleChestnut', navigation_bundle())
  bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': 'ordinary-big'})
  assert params.get('ModelManager_DownloadRef') == 'ordinary-big'
  assert is_navigation_selected(params)
  # Model manager invokes completion only after its existing artifact SHA check.
  assert selection.complete_ordinary_selection(params, 'chestnut', {'ref': 'ordinary-big'}, 'ordinary-big')
  assert not params.get_bool('NavigationModelDrivingEnabled')
  assert params.get('ModelManager_ActiveBundle') == {'ref': 'ordinary-small'}
  assert params.get_bool('NavigationEnabled')


def test_cancel_is_shared_and_legacy_activation_is_rejected(params, offroad):
  bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': bridge.NAV_REF})
  bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': ''})
  assert params.get(selection.REQUEST_KEY) is None
  assert selection.selection_status(params)['state'] == 'cancelled'
  before = copy.deepcopy(params.values)
  for enabled in (False, True):
    with pytest.raises(NavigationModelDisabled, match='not writable settings'):
      bridge.apply_remote_model_settings(params, {'NavigationModelDrivingEnabled': enabled})
    assert params.values == before


def test_revision_guard_refuses_stale_remote_choice_without_mutation(params, offroad):
  revision = bridge.project_get_param(params, bridge.REVISION_KEY, None).decode()
  bridge.apply_remote_model_settings(params, {bridge.REVISION_KEY: revision, 'ModelManager_DownloadRef': bridge.NAV_REF})
  before = copy.deepcopy(params.values)
  with pytest.raises(NavigationModelDisabled, match='selection changed'):
    bridge.apply_remote_model_settings(params, {bridge.REVISION_KEY: revision, 'ModelManager_ActiveBundleChestnut': {}})
  assert params.values == before


@pytest.mark.parametrize('updates', [
  {'ModelManager_DownloadRef': 'navigation:big-nav-v2'},
  {'ModelManager_DownloadRef': 'not-in-current-catalog'},
  {'ModelManager_ActiveBundleChestnut': {'ref': 'navigation:big-nav-v2'}},
  {'NavigationModelManifest': '/tmp/unverified.json'},
  {'NavigationModelCandidate': 'big-nav-v2'},
  {'NavigationModelDrivingEnabled': 'yes'},
  {'ModelManager_DownloadRef': bridge.NAV_REF, 'NavigationModelDrivingEnabled': False},
])
def test_unsafe_or_conflicting_wire_values_do_not_mutate_selection(params, updates):
  before = copy.deepcopy(params.values)
  with pytest.raises(NavigationModelDisabled):
    bridge.apply_remote_model_settings(params, updates)
  assert params.values == before


def test_frontend_forceoffroad_cannot_bypass_device_guard(params):
  before = copy.deepcopy(params.values)
  with patch.object(selection, 'require_offroad', side_effect=NavigationModelDisabled('deviceState.started is true')):
    with pytest.raises(NavigationModelDisabled, match='deviceState.started'):
      bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': bridge.NAV_REF})
  assert params.values == before


def test_backup_never_restores_proof_status_or_pending_downloads(params):
  before = copy.deepcopy(params.values)
  unsafe = {key: base64.b64encode(b'ignored').decode() for key in bridge.PROTECTED_KEYS |
            {bridge.REVISION_KEY, 'ModelManager_DownloadRef', 'NavigationModelDrivingEnabled'}}
  unsafe['UnrelatedSetting'] = base64.b64encode(b'keep').decode()
  assert bridge.model_restore_settings(params, unsafe) == {'UnrelatedSetting': unsafe['UnrelatedSetting']}
  assert params.values == before


@pytest.fixture
def rpc_device(tmp_path, monkeypatch, params):
  """Actual RPC methods, typed persistent Params, and the production queue."""
  root = str(tmp_path / 'params')
  monkeypatch.setenv('PARAMS_ROOT', root)
  native = Params(root)
  for key, value in params.values.items():
    native.put(key, value, block=True)
  from openpilot.sunnypilot.sunnylink.athena import sunnylinkd
  from openpilot.selfdrive.navigation import download
  monkeypatch.setattr(sunnylinkd, 'params', native)
  # These RPC tests exercise queue/admission publication; streamed installer
  # bytes and registration are covered separately by the download/preparation tests.
  monkeypatch.setattr(download, 'prepare_downloaded_model', lambda *args, **kwargs: None)
  return SimpleNamespace(params=native, rpc=sunnylinkd, root=tmp_path)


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
  assert [item['ref'] for item in catalog['bundles'] if item['display_name'] not in OPTIONAL_CHESTNUT_NAMES] == ['ordinary-big', bridge.NAV_REF]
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
  params.put('ModelManager_ModelsCache_Chestnut', cache)
  bundles = get_cached_bundles(params, 'chestnut')
  expected = (OPTIONAL_CHESTNUT_NAMES - {model.name}) | {'existing-big', official['display_name']}
  assert len(bundles) == len(expected)
  assert {bundle.displayName for bundle in bundles} == expected
  projected = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', json.dumps(cache).encode()))['bundles']
  assert [item for item in projected if item['display_name'] == official['display_name']] == [official]
  assert len(projected) == len(bundles) + 1  # corrected Bigv2 is projected separately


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
  params.put('ModelManager_ModelsCache_Chestnut', source)
  cached = get_cached_bundles(params, 'chestnut')
  projected = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', json.dumps(source).encode()))['bundles']
  winner = 'plain' if recompiled else model.ref
  expected = {earlier['ref'], winner} | {other.ref for other in OPTIONAL_MODELS if other != model}
  assert {row.ref for row in cached} == expected and len(cached) == len(expected)
  assert {row['ref'] for row in projected} == expected | {bridge.NAV_REF} and len(projected) == len(expected) + 1
  assert next(row for row in cached if row.ref == winner).models[0].artifact.downloadUri.sha256 == model.sha256


@pytest.mark.parametrize('in_use', ['active', 'pending'])
def test_catalog_refresh_keeps_selected_or_downloading_pinned_file(params, offroad, in_use):
  model = next(model for model in OPTIONAL_MODELS if model.name == 'Fairy Tale 2')
  if in_use == 'active':
    params.put('ModelManager_ActiveBundleChestnut', {'ref': model.ref})
  else:
    bridge.apply_remote_model_settings(params, {'ModelManager_DownloadRef': model.ref})
  before = copy.deepcopy(params.values)
  official = {**catalog_bundle('different-official-ref'), 'display_name': 'Fairy Tale Model v2 (December 10, 2026)'}
  earlier = {**catalog_bundle('earlier-version'), 'display_name': 'Fairy Tale Model v1.1 (November 20, 2026)'}
  source = {'bundles': [earlier, official]}
  params.put('ModelManager_ModelsCache_Chestnut', source)
  cached = get_cached_bundles(params, 'chestnut')
  pinned, = [row for row in cached if row.ref == model.ref]
  assert pinned.models[0].artifact.downloadUri.sha256 == model.sha256
  assert any(row.ref == earlier['ref'] for row in cached)
  response = json.loads(bridge.project_get_param(params, 'ModelManager_ModelsCache_Chestnut', json.dumps(source).encode()))
  assert {row.ref for row in cached} == {row['ref'] for row in response['bundles']} - {bridge.NAV_REF}
  assert official['ref'] not in {row.ref for row in cached}
  for key in (*selection.SELECTION_KEYS, selection.REQUEST_KEY, 'ModelManager_DownloadRef'):
    assert params.get(key) == before.get(key)


def test_actual_rpc_nav_selection_is_pending_until_shared_admission_completes(rpc_device, offroad):
  p, rpc = rpc_device.params, rpc_device.rpc
  manifest = rpc_device.root / 'registered-manifest.json'
  permit = SimpleNamespace(manifest_path=manifest, model_id=bridge.MODEL_ID, artifact_path=bridge.ARTIFACT)
  before = {key: p.get(key) for key in ('ModelManager_ActiveBundle', 'ModelManager_ActiveBundleChestnut')}
  rpc.saveParams({'ModelManager_DownloadRef': wire(bridge.NAV_REF)})
  assert selection.selection_status(p)['state'] == 'pending'
  # The existing hosted frontend polls this ref and sends an empty ref to
  # cancel. It must remain visible until admission commits the new selection.
  assert rpc_value(rpc.getParams(['ModelManager_DownloadRef']), 'ModelManager_DownloadRef') == bridge.NAV_REF
  assert not p.get_bool('NavigationModelDrivingEnabled')
  with patch.object(selection, 'candidate_status', return_value={'registered': True}), \
       patch.object(selection, 'admit_candidate', return_value=permit) as admit, \
       patch.object(selection, 'validate_admission') as validate:
    selection.process_pending_selection(p)
  admit.assert_called_once_with(p, candidate_id=bridge.MODEL_ID)
  validate.assert_called_once_with(permit, p, allow_unselected_manifest=True)
  assert is_navigation_selected(p)
  assert p.get('NavigationModelManifest') == str(manifest)
  assert p.get('ModelManager_DownloadRef') is None
  assert p.get('ModelManager_ActiveBundle') == before['ModelManager_ActiveBundle']
  assert p.get('ModelManager_ActiveBundleChestnut')['ref'] == bridge.NAV_REF
  response = rpc.getParams(['ModelManager_ActiveBundleChestnut'])
  assert json.loads(rpc_value(response, 'ModelManager_ActiveBundleChestnut'))['ref'] == bridge.NAV_REF
  assert 'selected' in rpc_value(response, bridge.STATUS_KEY).lower()


def test_current_hosted_cancel_clears_native_download_request_and_keeps_selected_model(rpc_device, offroad):
  p, rpc = rpc_device.params, rpc_device.rpc
  before = {key: p.get(key) for key in selection.SELECTION_KEYS}
  rpc.saveParams({'ModelManager_DownloadRef': wire(bridge.NAV_REF)})
  assert p.get('ModelManager_DownloadRef') == bridge.NAV_REF
  rpc.saveParams({'ModelManager_DownloadRef': wire('')})
  response = rpc.getParams(['ModelManager_DownloadRef', 'ModelManager_ActiveBundleChestnut'])
  assert rpc_value(response, 'ModelManager_DownloadRef') == ''
  assert p.get(selection.REQUEST_KEY) is None
  assert rpc_value(response, bridge.STATUS_KEY).startswith('Cancelled:')
  assert before == {key: p.get(key) for key in before}


def test_actual_rpc_admission_failure_preserves_previous_selection(rpc_device, offroad):
  p, rpc = rpc_device.params, rpc_device.rpc
  before = {key: p.get(key) for key in selection.SELECTION_KEYS}
  rpc.saveParams({'ModelManager_DownloadRef': wire(bridge.NAV_REF)})
  with patch.object(selection, 'candidate_status', return_value={'registered': True}), \
       patch.object(selection, 'admit_candidate', side_effect=NavigationModelDisabled('Artifact integrity mismatch')):
    selection.process_pending_selection(p)
  assert selection.selection_status(p)['state'] == 'failed'
  assert 'Artifact integrity mismatch' in rpc_value(rpc.getParams(['ModelManager_DownloadRef']), bridge.STATUS_KEY)
  assert before == {key: p.get(key) for key in before}


def test_actual_rpc_default_replaces_bigv2_after_ready_without_touching_small_or_maps(rpc_device, offroad):
  p, rpc = rpc_device.params, rpc_device.rpc
  p.put('ModelManager_ActiveBundleChestnut', navigation_bundle(), block=True)
  fallback = p.get('ModelManager_ActiveBundle')
  rpc.saveParams({'ModelManager_ActiveBundleChestnut': wire({})})
  assert is_navigation_selected(p)
  with patch.object(selection, '_default_ready') as ready:
    selection.process_pending_selection(p)
  ready.assert_called_once_with('chestnut')
  assert not p.get_bool('NavigationModelDrivingEnabled')
  assert p.get('ModelManager_ActiveBundleChestnut') is None
  assert p.get('ModelManager_ActiveBundle') == fallback and p.get_bool('NavigationEnabled')
  assert selection.selection_status(p)['selected_ref'] == selection.DEFAULT_REF


@pytest.mark.parametrize('update', [{'ModelManager_DownloadRef': ''}, {'ModelManager_ActiveBundleChestnut': {}}])
def test_actual_rpc_stale_client_cannot_cancel_or_replace_new_request(rpc_device, offroad, update):
  p, rpc = rpc_device.params, rpc_device.rpc
  revision = rpc_value(rpc.getParams([bridge.REVISION_KEY]), bridge.REVISION_KEY)
  rpc.saveParams({'ModelManager_DownloadRef': wire(bridge.NAV_REF), bridge.REVISION_KEY: wire(revision)})
  pending = p.get(selection.REQUEST_KEY)
  with pytest.raises(NavigationModelDisabled, match='selection changed'):
    rpc.saveParams({**{key: wire(value) for key, value in update.items()}, bridge.REVISION_KEY: wire(revision)})
  assert p.get(selection.REQUEST_KEY) == pending
  assert not p.get_bool('NavigationModelDrivingEnabled')


def test_actual_rpc_onroad_refusal_does_not_queue_or_change_model(rpc_device):
  p, rpc = rpc_device.params, rpc_device.rpc
  before = {key: p.get(key) for key in (*selection.SELECTION_KEYS, selection.REQUEST_KEY, selection.STATE_KEY)}
  with patch.object(selection, 'require_offroad', side_effect=NavigationModelDisabled('deviceState.started is true')):
    with pytest.raises(NavigationModelDisabled, match='deviceState.started'):
      rpc.saveParams({'ModelManager_DownloadRef': wire(bridge.NAV_REF)})
  assert before == {key: p.get(key) for key in before}


@pytest.mark.parametrize('key,value', [
  ('ModelManager_ActiveBundleUSBGPU', {'ref': 'stale-legacy-big'}),
  ('ModelManager_BundleSlotsMigrated', False),
  ('ModelRunnerTypeCache', 0),
])
def test_actual_rpc_cannot_write_legacy_or_derived_model_state(rpc_device, key, value):
  p, rpc = rpc_device.params, rpc_device.rpc
  before = {name: p.get(name) for name in (*selection.SELECTION_KEYS, key)}
  rpc.saveParams({key: wire(value)})
  assert before == {name: p.get(name) for name in before}
  with pytest.raises(NavigationModelDisabled, match='not writable settings'):
    bridge.apply_remote_model_settings(p, {key: value})
  assert before == {name: p.get(name) for name in before}


def test_native_camelcase_retired_hash_is_not_a_restorable_model(params):
  updates = {'ModelManager_ActiveBundleChestnut': {'ref': 'ordinary-big', 'models': [
    {'artifact': {'downloadUri': {'sha256': bridge.RETIRED_SHA256}}}]}}
  before = copy.deepcopy(params.values)
  with pytest.raises(NavigationModelDisabled, match='Original Bigv2 is retired'):
    bridge.apply_remote_model_settings(params, updates)
  assert params.values == before


def test_shared_restore_also_discards_legacy_and_derived_model_fields(params):
  before = copy.deepcopy(params.values)
  updates = {'ModelManager_ActiveBundleUSBGPU': {'ref': 'stale-big'}, 'ModelManager_BundleSlotsMigrated': False,
             'ModelRunnerTypeCache': 0, 'UnrelatedSetting': 'preserved'}
  assert selection.model_restore_settings(params, updates) == {'UnrelatedSetting': 'preserved'}
  assert params.values == before


@pytest.mark.parametrize('enabled', [False, True])
def test_actual_rpc_rejects_retired_toggle_before_any_mutation(rpc_device, enabled):
  p, rpc = rpc_device.params, rpc_device.rpc
  before = {key: p.get(key) for key in (*selection.SELECTION_KEYS, selection.REQUEST_KEY, selection.STATE_KEY, 'NavigationEnabled')}
  with pytest.raises(NavigationModelDisabled, match='retired'):
    rpc.saveParams({'NavigationModelDrivingEnabled': wire(enabled), 'NavigationEnabled': wire(False)})
  assert before == {key: p.get(key) for key in before}


def test_canonical_bigv2_slot_write_uses_the_same_explicit_selection_queue(params, offroad):
  before = copy.deepcopy(params.get('ModelManager_ActiveBundleChestnut'))
  bridge.apply_remote_model_settings(params, {'ModelManager_ActiveBundleChestnut': navigation_bundle()})
  assert params.get(selection.REQUEST_KEY)['ref'] == bridge.NAV_REF
  assert params.get('ModelManager_ActiveBundleChestnut') == before


def test_backup_corrected_bundle_does_not_silently_replace_current_model(params):
  before = copy.deepcopy(params.values)
  saved = {'ModelManager_ActiveBundleChestnut': wire(navigation_bundle()),
           'NavigationModelDrivingEnabled': wire(True),
           'UnrelatedSetting': wire('keep')}
  assert bridge.model_restore_settings(params, saved) == {'UnrelatedSetting': saved['UnrelatedSetting']}
  assert params.values == before
