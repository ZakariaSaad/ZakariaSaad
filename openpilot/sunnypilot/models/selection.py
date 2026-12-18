"""One off-road selection queue for SunnyLink, Models and downloads.

The queue records explicit user intent, never infers activation from a catalog
refresh or a reboot. Artifact preparation happens before publishing any selection.
"""
from contextlib import contextmanager
import copy
import fcntl
from pathlib import Path
import threading
import uuid

from openpilot.sunnypilot.models.offroad import ModelSelectionError, require_offroad

DEFAULT_REF = 'Default'
UNAVAILABLE = -1
REQUEST_KEY = 'ModelManager_SelectionRequest'
STATE_KEY = 'ModelManager_SelectionState'
SLOTS = {'qcom': 'ModelManager_ActiveBundle', 'chestnut': 'ModelManager_ActiveBundleChestnut'}
SELECTION_KEYS = ('ModelManager_ActiveBundle', 'ModelManager_ActiveBundleChestnut', 'ModelRunnerTypeCache')
_THREAD_LOCK = threading.RLock()


# Old model slots and backups may identify a removed model only by its digest.
_OBSOLETE_HASHES = ('feb2532e2fcd65375ca61d82b1ce16b397244683cb2b183aead316f26454feb4',
                    '4f4c215db8ad33f2fa074fb6075e2a48ae5c8d766e3c2f9842acf8094c1a919c')


def is_retired_bundle(bundle):
  """Recognize legacy saved bundles and catalog entries without reading files."""
  if not isinstance(bundle, dict):
    return False
  if any(str(bundle.get(key, '')).removeprefix('navigation:') in ('big-nav-v2', 'big-nav-v2-map-fp32')
         for key in ('id', 'ref', 'navigation_model_id', 'internalName', 'short_name')) or bundle.get('artifact_sha256') in _OBSOLETE_HASHES:
    return True
  artifacts = [bundle.get('compiled_artifact')]
  models = bundle.get('models', [])
  if isinstance(models, list):
    artifacts.extend(model.get('artifact') for model in models if isinstance(model, dict))
  for artifact in artifacts:
    if not isinstance(artifact, dict):
      continue
    if artifact.get('sha256') in _OBSOLETE_HASHES:
      return True
    for key in ('downloadUri', 'download_uri'):
      uri = artifact.get(key)
      if isinstance(uri, dict) and uri.get('sha256') in _OBSOLETE_HASHES:
        return True
  return False


@contextmanager
def _lock(params):
  with _THREAD_LOCK:
    if not hasattr(params, 'get_param_path'):
      yield
      return
    path = Path(params.get_param_path(STATE_KEY)).parent / '.model-selection.lock'
    with path.open('a') as stream:
      fcntl.flock(stream, fcntl.LOCK_EX)
      try:
        yield
      finally:
        fcntl.flock(stream, fcntl.LOCK_UN)


def _record(params, key):
  value = params.get(key)
  return value if isinstance(value, dict) else {}


def _put(params, key, value):
  if value is None:
    params.remove(key)
  else:
    params.put(key, value, block=True)
  actual = params.get(key)
  if actual != value:
    raise ModelSelectionError('Could not persist ' + key)


def pending_request_id(params):
  return _record(params, REQUEST_KEY).get('id')


def _current(params, request):
  return bool(request.get('id')) and pending_request_id(params) == request['id']


def _state(params, request, state, message):
  _put(params, STATE_KEY, {'id': request.get('id', ''), 'ref': request.get('ref', ''),
                          'source': request.get('source', 'chestnut'), 'state': state, 'message': message})


def _selected_ref(params, source='chestnut'):
  bundle = params.get(SLOTS[source])
  return bundle.get('ref', DEFAULT_REF) if isinstance(bundle, dict) and bundle else DEFAULT_REF


def selection_status(params):
  record = _record(params, STATE_KEY)
  request = _record(params, REQUEST_KEY)
  source = request.get('source', record.get('source', 'chestnut'))
  source = source if source in SLOTS else 'chestnut'
  selected = _selected_ref(params, source)
  state, message = record.get('state', 'selected'), record.get('message', 'Selected model applies on the next drive.')
  if params.get('ModelRunnerTypeCache') == UNAVAILABLE and not request:
    state, message = 'failed', 'Driving model unavailable. Restore the QCOM model or installed default before driving.'
  if request and request.get('id') != record.get('id'):
    state, message = 'pending', 'Model selection is pending; current selections remain in use.'
  return {**record, 'state': state, 'message': message, 'source': source,
          'ref': request.get('ref', record.get('ref', selected)), 'selected_ref': selected,
          'request_id': request.get('id', ''), 'revision': record.get('id', '')}


def _guard(params, offroad):
  if not offroad:
    raise ModelSelectionError('Model changes are available only while genuinely off road and disengaged')
  require_offroad(params)


def _ordinary_bundle(params, source, ref):
  from openpilot.sunnypilot.models.fetcher import get_cached_bundles
  for bundle in get_cached_bundles(params, source):
    if bundle.ref == ref:
      return bundle.to_dict()
  raise ModelSelectionError('The requested ordinary model is not in the current device catalog; refresh the model list')


def request_model_selection(params, *, source, ref, offroad, origin='device_ui', expected_revision=None):
  if source not in SLOTS or not isinstance(ref, str) or not ref:
    raise ModelSelectionError('Invalid model selection')
  if is_retired_bundle({'ref': ref}):
    raise ModelSelectionError('This model is no longer supported')
  if ref != DEFAULT_REF:
    _ordinary_bundle(params, source, ref)
  _guard(params, offroad)
  with _lock(params):
    require_offroad(params)
    if expected_revision is not None and expected_revision != _record(params, STATE_KEY).get('id', ''):
      raise ModelSelectionError('Stale model selection; refresh SunnyLink before selecting again')
    # Repeated in-flight delivery is idempotent. Only an explicit selection
    # can replace the canonical slot after artifact preparation.
    current = _record(params, REQUEST_KEY)
    if current.get('phase') == 'committing':
      raise ModelSelectionError('Model selection is being committed; wait for recovery/completion')
    if current.get('ref') == ref and current.get('source') == source and current.get('phase') != 'committing':
      return selection_status(params)
    request = {'schema': 1, 'id': uuid.uuid4().hex, 'source': source, 'ref': ref, 'origin': origin,
               'phase': 'pending'}
    previous = {key: copy.deepcopy(params.get(key)) for key in (REQUEST_KEY, STATE_KEY, 'ModelManager_DownloadRef')}
    try:
      _put(params, REQUEST_KEY, request)
      _put(params, 'ModelManager_DownloadRef', None if ref == DEFAULT_REF else ref)
      _state(params, request, 'pending', 'Selection pending; the previous model remains selected until preparation succeeds.')
    except Exception as error:
      failures = []
      for key, value in previous.items():
        try:
          if params.get(key) != value:
            _put(params, key, value)
        except Exception as restore_error:
          failures.append(str(restore_error))
      detail = '; request rollback failed: ' + '; '.join(failures) if failures else ''
      raise ModelSelectionError(str(error) + detail) from error
    return selection_status(params)


def cancel_model_selection(params, *, offroad=True, origin='device_ui', expected_revision=None):
  _guard(params, offroad)
  with _lock(params):
    require_offroad(params)
    if expected_revision is not None and expected_revision != _record(params, STATE_KEY).get('id', ''):
      raise ModelSelectionError('Stale model selection; refresh SunnyLink before selecting again')
    request = _record(params, REQUEST_KEY)
    if request.get('phase') == 'committing':
      raise ModelSelectionError('Model selection is being committed; wait for completion')
    _put(params, REQUEST_KEY, None)
    _put(params, 'ModelManager_DownloadRef', None)
    _state(params, {'id': uuid.uuid4().hex, 'source': request.get('source', 'chestnut'), 'ref': _selected_ref(params)},
           'cancelled', 'Selection cancelled; previous model settings preserved.')
    return selection_status(params)


def report_download_state(params, ref, state, message='', *, request_id):
  with _lock(params):
    request = _record(params, REQUEST_KEY)
    if request.get('ref') != ref or request.get('id') != request_id:
      return
    _state(params, request, state, message or ('Preparing ordinary model: ' + state))
    if state in ('failed', 'cancelled'):
      _put(params, REQUEST_KEY, None)
      if params.get('ModelManager_DownloadRef') == request.get('ref'):
        _put(params, 'ModelManager_DownloadRef', None)


def _restore(params, previous):
  # Never publish obsolete slots, even transiently while recovering an upgrade.
  if any(is_retired_bundle(previous.get(key)) for key in SLOTS.values()):
    previous = {key: None if is_retired_bundle(value) else value for key, value in previous.items()}
    previous['ModelRunnerTypeCache'] = None
  failures = []
  for key in SELECTION_KEYS:
    if key not in previous:
      continue
    try:
      if params.get(key) != previous[key]:
        _put(params, key, previous[key])
    except Exception as error:
      failures.append(str(error))
  if failures:
    raise ModelSelectionError('Selection rollback needs attention: ' + '; '.join(failures))


def _commit(params, request, changes):
  require_offroad(params)
  with _lock(params):
    require_offroad(params)
    if not _current(params, request):
      return False
    previous = {key: copy.deepcopy(params.get(key)) for key in SELECTION_KEYS}
    journal = {**request, 'phase': 'committing', 'previous': previous}
    _put(params, REQUEST_KEY, journal)
    try:
      for key, value in changes.items():
        _put(params, key, value)
      # The manager can start a drive while the journal is open. Readers still
      # see "previous" at this point; defer publication until the next off-road tick.
      if not params.get_bool('IsOffroad') or params.get_bool('IsEngaged') or (
          request['ref'] != DEFAULT_REF and params.get('ModelManager_DownloadRef') != request['ref']):
        _restore(params, previous)
        _put(params, REQUEST_KEY, request)
        _state(params, request, 'pending', 'Waiting until off road.')
        return False
      # Completed state is written before clearing the journal. Recovery can
      # distinguish an interrupted successful commit from a partial write.
      _state(params, request, 'selected', 'Model selection completed; applies on the next drive. Controls are not engaged.')
      _put(params, REQUEST_KEY, None)
      if params.get('ModelManager_DownloadRef') == request['ref']:
        _put(params, 'ModelManager_DownloadRef', None)
      return True
    except Exception as error:
      try:
        _restore(params, previous)
      except Exception as rollback_error:
        _state(params, request, 'failed', f'{error}; {rollback_error}')
        raise
      _state(params, request, 'failed', str(error))
      _put(params, REQUEST_KEY, None)
      if params.get('ModelManager_DownloadRef') == request['ref']:
        _put(params, 'ModelManager_DownloadRef', None)
      raise


def _default_ready(source):
  from openpilot.common.basedir import BASEDIR
  directory = Path(BASEDIR) / 'openpilot/selfdrive/modeld/models'
  names = ['big_driving_tinygrad.pkl'] if source == 'chestnut' else ['driving_tinygrad.pkl']
  for name in names:
    path = directory / name
    with path.open('rb') as stream:
      header = stream.read(100)
    if not header or header.startswith(b'version https://git-lfs.github.com/'):
      raise ModelSelectionError('The installed default model is incomplete: ' + name)


def _recover_or_migrate(params):
  with _lock(params):
    request = _record(params, REQUEST_KEY)
    if request.get('phase') == 'committing':
      state = _record(params, STATE_KEY)
      if state.get('id') != request.get('id') or state.get('state') != 'selected':
        _restore(params, request.get('previous', {}))
        _state(params, request, 'failed', 'An interrupted model switch was rolled back. Select the intended model again.')
      _put(params, REQUEST_KEY, None)
      if params.get('ModelManager_DownloadRef') == request.get('ref'):
        _put(params, 'ModelManager_DownloadRef', None)
    # Interrupted transactions can carry obsolete models in either the previous
    # slot or the request itself. Never infer a replacement from saved intent.
    for key in (*SLOTS.values(), REQUEST_KEY, STATE_KEY):
      if is_retired_bundle(params.get(key)):
        _put(params, key, None)
        if key in SLOTS.values():
          _put(params, 'ModelRunnerTypeCache', None)
    if is_retired_bundle({'ref': params.get('ModelManager_DownloadRef')}):
      _put(params, 'ModelManager_DownloadRef', None)


def process_pending_selection(params, *, standby_ref=None):
  """Manager tick. True means this request is handled/deferred, not a download."""
  if not params.get_bool('IsOffroad') or params.get_bool('IsEngaged'):
    return True
  try:
    require_offroad(params)
  except ModelSelectionError:
    return True
  _recover_or_migrate(params)
  request = _record(params, REQUEST_KEY)
  if not request:
    return False
  if request.get('ref') == DEFAULT_REF and request.get('source') == 'qcom' and params.get(SLOTS['chestnut']):
    # Resetting the small slot with a custom big model needs the same
    # implicit standby as a big-first install. Keep the previous pair meanwhile.
    with _lock(params):
      if not _current(params, request) or standby_ref is None:
        return True
      request['ref'] = standby_ref()
      _put(params, REQUEST_KEY, request)
  if request.get('ref') != DEFAULT_REF:
    # DownloadRef clears on reboot/road transition; only a persisted explicit
    # request may restore it. No request means no automatic model reselection.
    with _lock(params):
      if _current(params, request) and params.get('ModelManager_DownloadRef') != request.get('ref'):
        _put(params, 'ModelManager_DownloadRef', request['ref'])
    return False
  with _lock(params):
    if not _current(params, request):
      return True
    _state(params, request, 'preparing', 'Checking existing model files; previous selection remains in use.')
  try:
    _default_ready(request['source'])
    changes = {SLOTS[request['source']]: None, 'ModelRunnerTypeCache': None}
    _commit(params, request, changes)
  except Exception as error:
    with _lock(params):
      if _current(params, request):
        if _record(params, REQUEST_KEY).get('phase') != 'committing':
          _put(params, REQUEST_KEY, None)
          if params.get('ModelManager_DownloadRef') == request['ref']:
            _put(params, 'ModelManager_DownloadRef', None)
        _state(params, request, 'failed', str(error))
    return True
  return True


def complete_ordinary_selection(params, source, bundle_dict, expected_ref, *, request_id, standby=None):
  """Called only after manager SHA checks; refuses stale or on-road completion."""
  from openpilot.sunnypilot.models.helpers import _parse_active_bundle, bundle_ready, chestnut_present, get_selected_bundle, runner_for_slots

  if source not in SLOTS or not isinstance(bundle_dict, dict) or is_retired_bundle(bundle_dict) or bundle_dict.get('ref') != expected_ref:
    raise ModelSelectionError('Ordinary model completion identity mismatch')
  if params.get('ModelManager_DownloadRef') != expected_ref:
    return False
  if not params.get_bool('IsOffroad') or params.get_bool('IsEngaged'):
    report_download_state(params, expected_ref, 'pending', 'Downloaded; waiting for a genuine off-road transition.', request_id=request_id)
    return False
  try:
    require_offroad(params)
  except ModelSelectionError as error:
    report_download_state(params, expected_ref, 'pending', str(error), request_id=request_id)
    return False
  with _lock(params):
    request = _record(params, REQUEST_KEY)
    if request.get('id') != request_id or params.get('ModelManager_DownloadRef') != expected_ref:
      return False
    if request and (request.get('ref') != expected_ref or request.get('source') != source):
      return False
    if not request:
      # Background recovery may fill an empty slot or repair the same preference.
      # A bare/background big download is not an explicit selection request.
      if source != 'qcom' or _selected_ref(params, 'qcom') not in (DEFAULT_REF, expected_ref):
        _put(params, 'ModelManager_DownloadRef', None)
        return False
      request = {'schema': 1, 'id': uuid.uuid4().hex, 'source': source, 'ref': expected_ref, 'phase': 'pending', 'origin': 'manager'}
    # Validate the pair before publishing either slot. Reusing a saved
    # standby must not rewrite its metadata or replace the user's choice.
    selected = _parse_active_bundle(bundle_dict)
    if not bundle_ready(selected):
      raise ModelSelectionError('Selected driving model is incomplete or incompatible')
    changes = {}
    if source == 'chestnut':
      big = selected
      small = get_selected_bundle(params, 'qcom')
      if standby is not None and small is None:
        small = _parse_active_bundle(standby)
        changes[SLOTS['qcom']] = standby
      if not bundle_ready(small):
        raise ModelSelectionError('QCOM standby is incomplete or incompatible')
    else:
      small, big = selected, get_selected_bundle(params, 'chestnut')
    changes[SLOTS[source]] = bundle_dict
    changes['ModelRunnerTypeCache'] = runner_for_slots(small, big, chestnut_present())
    if request_id is None:
      _put(params, REQUEST_KEY, request)
  return _commit(params, request, changes)


def model_restore_settings(params, updates):
  protected = {REQUEST_KEY, STATE_KEY, 'ModelManager_DownloadRef', 'ModelManager_SelectionStatus', 'ModelManager_SelectionRevision',
               'ModelManager_ActiveBundleUSBGPU', 'ModelManager_BundleSlotsMigrated', 'ModelRunnerTypeCache'}
  remaining = {key: value for key, value in updates.items() if key not in protected}
  for key in SLOTS.values():
    if is_retired_bundle(remaining.get(key)):
      remaining.pop(key)
  if sum(key in remaining for key in SLOTS.values()) > 1:
    raise ModelSelectionError('Restore one model selection at a time; current selections are preserved')
  for source, key in SLOTS.items():
    if key in remaining:
      value = remaining.pop(key)
      if not isinstance(value, dict):
        raise ModelSelectionError('Invalid backed-up ordinary model selection')
      request_model_selection(params, source=source, ref=value.get('ref', DEFAULT_REF), offroad=True, origin='restore')
  return remaining
