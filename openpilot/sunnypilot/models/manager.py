"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import asyncio
import json
import os
from pathlib import Path
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import requests
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.common.hardware.hw import Paths

from openpilot.cereal import log, messaging, custom
from openpilot.sunnypilot.models import selection
from openpilot.sunnypilot.models.default_chestnut import DefaultChestnutDownloader, needs_default_chestnut_download
from openpilot.sunnypilot.models.fetcher import ModelFetcher
from openpilot.sunnypilot.models.helpers import (ACTIVE_BUNDLE_KEYS, bundle_ready, get_active_bundle, get_selected_bundle,
                                                  resolve_bundle_by_ref, validate_active_bundles, verify_file)
from openpilot.sunnypilot.models.upstream_chestnut import prepare_upstream_model

# (connect, read) seconds. read is per-request inactivity, not a total cap
DOWNLOAD_TIMEOUT = (30, 30)
# HuggingFace throttles each connection to ~1-2 MB/s but not the connection count; 12 saturates the device link
MAX_CONCURRENT_PIECES = 12
PIECE_SIZE = 8 * 1024 * 1024
PIECE_ATTEMPTS = 3  # per piece, before the transfer as a whole is retried
PIECE_BACKOFF = 1.0  # seconds, growing linearly: waits 1 s then 2 s between a piece's three attempts
DOWNLOAD_ATTEMPTS = 4  # whole-transfer attempts, each resuming from the sidecar
RETRY_BACKOFF = 2.0  # seconds, doubling: waits 2, 4 then 8 s between the four transfer attempts
RETRY_POLL = 0.25  # how often a backoff checks for a cancel
TRANSIENT_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
REPORT_INTERVAL = 0.5  # seconds between progress publications
# byte ranges count encoded bytes but iter_content yields decoded ones, so ask for an unencoded body
NO_COMPRESSION = {"Accept-Encoding": "identity"}
SPEED_SMOOTHING = 0.7  # weight of the previous speed sample in the published speed
SPEED_FLOOR = 0.05 * 1024 ** 2  # bytes/s; anything slower would only display as 0.0 MB/s, so it reads as no rate


# The Insight fork prepared CD210 for ordinary Chestnut fallback. The stock
# model and the automatic standby for other cars track master independently.
INSIGHT_STANDBY_REF = "5b6436a90cf6902b8aaa71c2b6f3d7164d8ae391"


def _standby_ref(params, small_models):
  from opendbc.car.structs import car
  from openpilot.sunnypilot.models.model_name import DEFAULT_MODEL_REF
  from openpilot.sunnypilot.selfdrive.car.honda_longitudinal import confirmed_vehicle_identity, get_selected_car_identity

  raw = params.get("CarParamsPersistent")
  if raw and any(bundle.ref == INSIGHT_STANDBY_REF for bundle in small_models):
    try:
      cp = messaging.log_from_bytes(raw, car.CarParams)
      present, platform, brand = get_selected_car_identity(params)
      if confirmed_vehicle_identity(cp, platform, brand, selection_present=present) == ("HONDA_INSIGHT", "honda"):
        return INSIGHT_STANDBY_REF
    except Exception:
      cloudlog.exception("Unable to identify vehicle for standby model")
  return DEFAULT_MODEL_REF


class DownloadCancelled(Exception):
  pass


def _is_transient(e: BaseException) -> bool:
  if isinstance(e, requests.HTTPError):
    return e.response is not None and e.response.status_code in TRANSIENT_HTTP_STATUS
  return isinstance(e, (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError))


class _Progress:
  def __init__(self, done: set[int], done_bytes: int):
    self._bytes = done_bytes
    self._done = set(done)
    self._lock = threading.Lock()

  def add_bytes(self, n: int) -> None:
    with self._lock:
      self._bytes += n

  def mark_done(self, index: int) -> None:
    with self._lock:
      self._done.add(index)

  def snapshot(self) -> tuple[int, set[int]]:
    with self._lock:
      return self._bytes, set(self._done)


def _piece_ranges(total: int, piece_size: int) -> list[tuple[int, int]]:
  return [(start, min(start + piece_size, total)) for start in range(0, total, piece_size)]


def _sidecar_path(path: str) -> str:
  return f"{path}.download"


def _download_in_progress(path: str) -> bool:
  return os.path.isfile(_sidecar_path(path))


def _save_resume_state(path: str, layout: dict, done: set[int]) -> None:
  tmp = _sidecar_path(path) + ".tmp"
  with open(tmp, "w") as f:
    json.dump({**layout, "done": sorted(done)}, f)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, _sidecar_path(path))  # a power loss leaves the old sidecar or the new one, never a torn file
  dir_fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
  try:
    os.fsync(dir_fd)
  finally:
    os.close(dir_fd)


def _remove_download_state(path: str) -> None:
  for stale in (_sidecar_path(path), _sidecar_path(path) + ".tmp"):
    if os.path.isfile(stale):
      os.remove(stale)


def _prepare_target(path: str, layout: dict) -> set[int]:
  total = layout["total"]
  try:
    with open(_sidecar_path(path)) as f:
      state = json.load(f)
    if isinstance(state, dict) and all(state.get(k) == v for k, v in layout.items()) and os.path.getsize(path) == total:
      return {i for i in state.get("done", []) if isinstance(i, int)}
  except (OSError, ValueError, TypeError):  # missing, unreadable or malformed sidecar: start over
    pass
  _save_resume_state(path, layout, set())
  with open(path, "wb") as f:
    f.truncate(total)
  return set()


def _content_range_total(response: requests.Response) -> int | None:
  if response.status_code != 206:
    return None
  match = re.fullmatch(r"bytes \d+-\d+/(\d+)", response.headers.get("Content-Range", ""))
  return int(match.group(1)) if match else None


def _probe_size(url: str) -> tuple[int, bool]:
  with requests.get(url, headers={**NO_COMPRESSION, "Range": "bytes=0-0"}, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
    response.raise_for_status()
    total = _content_range_total(response)
    if total is not None:
      return total, True
    return int(response.headers.get("Content-Length", 0)), False


def _fetch_piece(url: str, path: str, index: int, start: int, end: int | None, progress: _Progress,
                 cancel: threading.Event, block_size: int) -> None:
  headers = {**NO_COMPRESSION, "Range": f"bytes={start}-{end - 1}"} if end is not None else NO_COMPRESSION
  label = f"{os.path.basename(path)} piece {index}"
  for attempt in range(PIECE_ATTEMPTS):
    written = 0
    try:
      with requests.get(url, headers=headers, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        if end is not None and response.status_code != 206:
          raise ValueError(f"server ignored byte range for {label}")
        with open(path, "r+b") as f:
          f.seek(start)
          for block in response.iter_content(chunk_size=block_size):
            if cancel.is_set():
              raise DownloadCancelled("Download cancelled")
            f.write(block)
            written += len(block)
            progress.add_bytes(len(block))
          if end is None:
            f.truncate()  # unknown length: the body defines the file size
          if end is not None and written != end - start:
            raise requests.exceptions.ConnectionError(f"short read: {written} of {end - start} bytes")
          f.flush()
          os.fsync(f.fileno())  # before it is recorded, so a power loss never leaves the sidecar naming unsynced bytes
      progress.mark_done(index)
      return
    except requests.RequestException as e:
      progress.add_bytes(-written)  # the piece restarts from scratch
      if not _is_transient(e) or attempt == PIECE_ATTEMPTS - 1:
        raise
      cloudlog.warning(f"retrying {label} after {type(e).__name__}: {e}")
      if cancel.wait(PIECE_BACKOFF * (1 + attempt)):
        raise DownloadCancelled("Download cancelled") from None


def _remove_file(path: str) -> None:
  if os.path.isfile(path):
    os.remove(path)


class ModelManagerSP:
  """Manages model downloads and status reporting"""

  # set while downloading outside of a user selection (stock chestnut model)
  _background_download = False

  def __init__(self):
    self.params = Params()
    self.model_fetcher = ModelFetcher(self.params)
    self.pm = messaging.PubMaster(["modelManagerSP"])
    self.sm = messaging.SubMaster(["deviceState"])
    self.chestnut_present = False
    self.available_models: list[custom.ModelManagerSP.ModelBundle] = []
    self.source_models: dict[str, list[custom.ModelManagerSP.ModelBundle]] = {}
    self.selected_bundle: custom.ModelManagerSP.ModelBundle = None
    self.active_bundle: custom.ModelManagerSP.ModelBundle = get_active_bundle(self.params, chestnut=self.chestnut_present)
    self._block_size = 128 * 1000  # 128 KB network read blocks
    self._download_start_times: dict[str, float] = {}  # Track start time per model
    self._download_ref: bytes | str | None = None
    self._default_chestnut = DefaultChestnutDownloader()

  def _onroad_or_engaged(self) -> bool:
    return self.params.get_bool("IsOffroad") is False or self.params.get_bool("IsEngaged") is True

  def _download_interrupted(self) -> bool:
    if self._onroad_or_engaged():
      return True
    if self._background_download:
      # a user selection takes the link over from a background download
      return self.params.get("ModelManager_DownloadRef") is not None
    # only removal cancels: a different ref is a queued selection that
    # _release_download_ref leaves in place for the next tick
    return self.params.get("ModelManager_DownloadRef") is None

  def _release_download_ref(self) -> None:
    if self.params.get("ModelManager_DownloadRef") == self._download_ref and not selection.pending_request_id(self.params):
      self.params.remove("ModelManager_DownloadRef")
    self._download_ref = None

  def _sync_artifact_progress(self, source_artifact) -> None:
    if not self.selected_bundle:
      return
    for model in self.selected_bundle.models:
      artifact = model.artifact
      if artifact is not source_artifact and artifact.fileName == source_artifact.fileName:
        artifact.downloadProgress.status = source_artifact.downloadProgress.status
        artifact.downloadProgress.progress = source_artifact.downloadProgress.progress
        artifact.downloadProgress.eta = source_artifact.downloadProgress.eta
        artifact.downloadProgress.speed = source_artifact.downloadProgress.speed

  def _calculate_eta(self, filename: str, progress: float) -> int:
    if filename not in self._download_start_times or progress <= 0:
      return 60  # Default ETA for new downloads

    elapsed_time = time.monotonic() - self._download_start_times[filename]
    if elapsed_time <= 0:
      return 60

    total_estimated_time = (elapsed_time / progress) * 100
    eta = total_estimated_time - elapsed_time
    return max(1, int(eta))  # Return at least 1 second if download is ongoing

  def _set_progress(self, artifact, status, progress: float, eta: int = 0, speed: float = 0.0) -> None:
    artifact.downloadProgress.status = status
    artifact.downloadProgress.progress = progress
    artifact.downloadProgress.eta = eta
    artifact.downloadProgress.speed = speed
    self._sync_artifact_progress(artifact)
    self._report_status()

  def _publish_progress(self, artifact, done_bytes: int, total: int, speed: float) -> None:
    # held at 99 until the file passes its hash check
    progress = min(99.0, done_bytes / total * 100) if total > 0 else 0.0
    if speed > 0 and total > 0:
      eta = max(1, int((total - done_bytes) / speed))
    else:
      eta = self._calculate_eta(artifact.fileName, progress)
    self._set_progress(artifact, custom.ModelManagerSP.DownloadStatus.downloading, progress, eta, speed)
    artifact.downloadProgress.resuming = False  # shown only for the first report, when the bar jumps to the resumed point

  async def _report_until_done(self, tasks: list[asyncio.Future], artifact, progress: _Progress, path: str, layout: dict,
                               started: tuple[int, set[int], float]) -> None:
    pending = set(tasks)
    last_bytes, saved, last_time = started
    speed = 0.0
    while pending:
      done, pending = await asyncio.wait(pending, timeout=REPORT_INTERVAL)
      for task in done:
        task.result()  # re-raises a worker failure
      if self._download_interrupted():
        raise DownloadCancelled("Download cancelled")
      now = time.monotonic()
      done_bytes, done_pieces = progress.snapshot()
      if done_pieces != saved:
        _save_resume_state(path, layout, done_pieces)
        saved = done_pieces
      if (dt := now - last_time) > 0:
        instant = max(0.0, (done_bytes - last_bytes) / dt)  # bytes/s this tick; clamped since retried pieces can lower the byte count
        speed = instant if speed == 0 else SPEED_SMOOTHING * speed + (1 - SPEED_SMOOTHING) * instant
        if speed < SPEED_FLOOR:  # a stall decays toward 0 without reaching it, and a near-0 speed overflows the eta
          speed = 0.0
      last_time, last_bytes = now, done_bytes
      self._publish_progress(artifact, done_bytes, layout["total"], speed)

  async def _download_file(self, url: str, path: str, artifact) -> None:
    self._download_start_times[artifact.fileName] = time.monotonic()
    loop = asyncio.get_running_loop()

    total, ranged = await loop.run_in_executor(None, _probe_size, url)
    if self._download_interrupted():
      raise DownloadCancelled("Download cancelled")
    pieces: list[tuple[int, int | None]] = list(_piece_ranges(total, PIECE_SIZE)) if ranged else [(0, None)]
    layout = {"total": total, "piece_size": PIECE_SIZE, "ranged": ranged, "sha256": artifact.downloadUri.sha256}
    done = await loop.run_in_executor(None, _prepare_target, path, layout)
    resumed_bytes = sum(end - start for i, (start, end) in enumerate(pieces) if i in done and end is not None)
    progress = _Progress(done, resumed_bytes)  # the bar and eta start from the resumed pieces
    cancel = threading.Event()
    started = *progress.snapshot(), time.monotonic()  # before any worker can land bytes

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_PIECES) as pool:
      tasks = [loop.run_in_executor(pool, _fetch_piece, url, path, i, start, end, progress, cancel, self._block_size)
               for i, (start, end) in enumerate(pieces) if i not in done]
      try:
        await self._report_until_done(tasks, artifact, progress, path, layout, started)
      except BaseException as e:
        cancel.set()
        if isinstance(e, DownloadCancelled):
          artifact.downloadProgress.canceling = True
          self._set_progress(artifact, custom.ModelManagerSP.DownloadStatus.downloading, artifact.downloadProgress.progress)
        for task in tasks:
          task.cancel()  # drops queued pieces; running ones see the event at their next block
        await asyncio.gather(*tasks, return_exceptions=True)
        await loop.run_in_executor(None, pool.shutdown)  # let running pieces stop so none lands after the save
        _save_resume_state(path, layout, progress.snapshot()[1])
        raise

    _remove_download_state(path)
    artifact.downloadProgress.resuming = False
    del self._download_start_times[artifact.fileName]

  async def _download_with_retries(self, url: str, path: str, artifact) -> None:
    for attempt in range(DOWNLOAD_ATTEMPTS):
      try:
        await self._download_file(url, path, artifact)
        return
      except Exception as e:
        if not _is_transient(e) or attempt == DOWNLOAD_ATTEMPTS - 1:
          raise
        delay = RETRY_BACKOFF * 2 ** attempt
        cloudlog.warning(f"Retrying {artifact.fileName} in {delay:g}s after {type(e).__name__}: {e}")
        progress = artifact.downloadProgress
        self._set_progress(artifact, progress.status, progress.progress, progress.eta, 0.0)  # stalled: no speed
        deadline = time.monotonic() + delay
        while (remaining := deadline - time.monotonic()) > 0:
          if self._download_interrupted():
            raise DownloadCancelled("Download cancelled") from e
          await asyncio.sleep(min(RETRY_POLL, remaining))

  async def _process_artifact(self, artifact, destination_path: str, *, repair=False) -> None:
    if not artifact.downloadUri.uri:
      return None
    if self._download_interrupted():
      raise DownloadCancelled("Download cancelled")

    url = artifact.downloadUri.uri
    expected_hash = artifact.downloadUri.sha256
    filename = artifact.fileName
    if not filename or Path(filename).name != filename or filename in ('.', '..'):
      raise ValueError('Model artifacts must use a plain filename')
    full_path = os.path.join(destination_path, filename)
    status = custom.ModelManagerSP.DownloadStatus
    artifact.downloadProgress.resuming = False
    artifact.downloadProgress.canceling = False

    try:
      if _download_in_progress(full_path):
        cloudlog.info(f"Resuming interrupted download of {filename}")
        artifact.downloadProgress.resuming = True
      else:
        self._set_progress(artifact, status.verifying, 0)
        if await verify_file(full_path, expected_hash):
          self._set_progress(artifact, status.cached, 100)
          return

      # Keep master's resumable partials. Replacements stage separately so a
      # corrupt download cannot truncate a previously completed artifact.
      path = full_path
      if os.path.lexists(full_path):  # noqa: ASYNC240
        if Path(full_path).resolve() in self._protected_model_paths(repair=artifact if repair else None):  # noqa: ASYNC240
          raise ValueError('Refusing to overwrite a selected model artifact with different bytes: ' + filename)
        if repair or not _download_in_progress(full_path):
          path = full_path + '.part'
      if os.path.islink(path):  # noqa: ASYNC240
        raise ValueError('Cannot resume a model download through a symlink')
      self._set_progress(artifact, status.downloading, 0)
      if self._download_interrupted():
        raise DownloadCancelled("Download cancelled")
      await self._download_with_retries(url, path, artifact)
      self._set_progress(artifact, status.verifying, 99)
      try:
        prepare_upstream_model(path, url, expected_hash)
        if not await verify_file(path, expected_hash):
          raise ValueError(f"Hash validation failed for {filename}")
      except Exception:
        _remove_file(path)
        _remove_download_state(path)
        raise
      if self._download_interrupted():
        raise DownloadCancelled('Download cancelled before publication')
      if path != full_path:
        os.replace(path, full_path)
        _remove_download_state(full_path)

      self._set_progress(artifact, status.downloaded, 100)

    except DownloadCancelled:  # not a failure: the request handler clears the row
      self._download_start_times.pop(artifact.fileName, None)
      artifact.downloadProgress.eta = 0
      artifact.downloadProgress.speed = 0
      self._sync_artifact_progress(artifact)
      self._report_status()
      raise

    except Exception as e:
      cloudlog.error(f"Error downloading {filename}: {str(e)}")
      artifact.downloadProgress.status = status.failed
      artifact.downloadProgress.eta = 0
      artifact.downloadProgress.speed = 0
      self._sync_artifact_progress(artifact)
      if self.selected_bundle:
        self.selected_bundle.status = status.failed
      self._report_status()
      self._download_start_times.pop(artifact.fileName, None)
      raise

  async def _process_model(self, model, destination_path: str) -> None:
    """Processes a single model download including verification"""
    await self._process_artifact(model.artifact, destination_path)

  def _report_status(self) -> None:
    """Reports current status through messaging system"""
    msg = messaging.new_message('modelManagerSP', valid=True)
    model_manager_state = msg.modelManagerSP
    if self.selected_bundle:
      model_manager_state.selectedBundle = self.selected_bundle

    if self.active_bundle:
      model_manager_state.activeBundle = self.active_bundle

    model_manager_state.availableBundles = self.available_models
    self.pm.send('modelManagerSP', msg)

  def _standby(self):
    selected = get_selected_bundle(self.params, "qcom")
    if bundle_ready(selected):
      return None
    catalog = self.source_models["qcom"]
    ref = selected.ref if selected else _standby_ref(self.params, catalog)
    for bundle in catalog:
      if bundle.ref == ref:
        return bundle
    raise ValueError("QCOM standby is unavailable in the current catalog")

  async def _prepare_bundle(self, bundle, destination_path: str, source: str) -> None:
    selected = get_selected_bundle(self.params, "qcom") if source == "qcom" else None
    seen_artifacts = set()
    for model in bundle.models:
      artifact = model.artifact
      if not artifact.fileName:
        continue
      if artifact.fileName in seen_artifacts:
        artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.cached
        artifact.downloadProgress.progress = 100
        artifact.downloadProgress.eta = 0
        artifact.downloadProgress.speed = 0
      else:
        seen_artifacts.add(artifact.fileName)
        await self._process_artifact(artifact, destination_path, repair=selected is not None and selected.ref == bundle.ref)

  async def _download_bundle(self, model_bundle: custom.ModelManagerSP.ModelBundle, destination_path: str, source: str,
                             request_id: str | None = None) -> bool:
    self.selected_bundle = model_bundle
    self.selected_bundle.status = custom.ModelManagerSP.DownloadStatus.downloading
    for model in self.selected_bundle.models:
      model.artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.downloading
    self._report_status()
    os.makedirs(destination_path, exist_ok=True)

    try:
      await self._prepare_bundle(model_bundle, destination_path, source)
      standby = None
      if source == "chestnut" and not self._download_interrupted():
        if selection.pending_request_id(self.params) != request_id or self.params.get("ModelManager_DownloadRef") != self._download_ref:
          return False
        if standby := self._standby():
          # The first transfer may have outlived the original off-road snapshot.
          try:
            selection.require_offroad(self.params)
          except selection.ModelSelectionError as error:
            selection.report_download_state(self.params, self._download_ref, 'pending', str(error), request_id=request_id)
            return False
          selection.report_download_state(self.params, self._download_ref, 'preparing', 'Preparing QCOM standby.', request_id=request_id)
          await self._prepare_bundle(standby, destination_path, "qcom")
          standby.status = custom.ModelManagerSP.DownloadStatus.downloaded

      if self._download_interrupted():
        raise DownloadCancelled("Download cancelled")
      # Keep the requested row in progress until the guarded transaction commits.
      status = custom.ModelManagerSP.DownloadStatus.downloaded
      completed = selection.complete_ordinary_selection(self.params, source, {**model_bundle.to_dict(), "status": status},
                                                        self._download_ref, request_id=request_id, standby=standby.to_dict() if standby else None)
      if completed:
        self.selected_bundle.status = status
      self.active_bundle = get_active_bundle(self.params, chestnut=self.chestnut_present)
      return completed

    except DownloadCancelled:
      raise
    except Exception:
      if self.selected_bundle is not None:
        self.selected_bundle.status = custom.ModelManagerSP.DownloadStatus.failed
      raise

    finally:
      self._report_status()

  def download(self, model_bundle: custom.ModelManagerSP.ModelBundle, destination_path: str, source: str,
               request_id: str | None = None) -> bool:
    """Main entry point for downloading a model bundle"""
    return asyncio.run(self._download_bundle(model_bundle, destination_path, source, request_id))

  def download_background(self, artifacts: list[custom.ModelManagerSP.Artifact], destination_path: str) -> None:
    """Downloads artifacts that are not a user selection; a selection made meanwhile cancels them"""
    async def run():
      for artifact in artifacts:
        await self._process_artifact(artifact, destination_path)

    os.makedirs(destination_path, exist_ok=True)
    self._background_download = True
    try:
      asyncio.run(run())
    finally:
      self._background_download = False

  def _ensure_default_chestnut_model(self) -> None:
    if not needs_default_chestnut_download(self.params, self.chestnut_present):
      return
    if self.params.get("ModelManager_DownloadRef") is not None:
      return
    if not self._default_chestnut.should_attempt():
      return

    device_state = self.sm['deviceState']
    if device_state.networkType == log.DeviceState.NetworkType.none:
      return
    if device_state.networkMetered:
      cloudlog.debug("Skipping default chestnut model download on metered network")
      return

    try:
      self._default_chestnut.run(self)
    except Exception as e:
      cloudlog.exception(f"Default chestnut model download failed: {e}")

  def _process_download_requests(self) -> None:
    # loops so a ref queued during a download starts in the same tick, without
    # the bar dropping to idle for a tick between the two transfers
    last_ref = None
    while (ref_to_download := self.params.get("ModelManager_DownloadRef")) is not None:
      if ref_to_download == last_ref:  # a repeating ref falls back to the next tick instead of spinning
        return
      last_ref = ref_to_download
      resolved = resolve_bundle_by_ref(ref_to_download, self.source_models)
      if not resolved:
        return
      model_to_download, source = resolved
      self._download_ref = ref_to_download
      pending = False
      request_id = selection.pending_request_id(self.params)
      report = partial(selection.report_download_state, self.params, ref_to_download, request_id=request_id)
      try:
        report('downloading')
        completed = self.download(model_to_download, Paths.model_root(), source, request_id)
        pending = completed is False and self.params.get('ModelManager_DownloadRef') == ref_to_download
        self.selected_bundle = None
      except DownloadCancelled as e:
        self.selected_bundle = None
        pending = self._onroad_or_engaged()
        report('pending' if pending else 'cancelled', 'Waiting until off road.' if pending else str(e))
      except Exception as e:
        pending = self._onroad_or_engaged()
        report('pending' if pending else 'failed', str(e))
        cloudlog.exception(e)
      finally:
        # Explicit requests own their download ref, even on cancel/reselect
        # of the same model. Only release an unclaimed background ref here.
        if not pending and request_id is None:
          self._release_download_ref()
        else:
          self._download_ref = None
      if pending:
        return

  def _process_selections(self) -> None:
    if selection.process_pending_selection(self.params, standby_ref=lambda: _standby_ref(self.params, self.source_models["qcom"])):
      return
    validate_active_bundles(self.params, self.source_models)
    if get_selected_bundle(self.params, "chestnut") is not None and self.params.get("ModelManager_DownloadRef") is None:
      if standby := self._standby():
        self.params.put("ModelManager_DownloadRef", standby.ref, block=True)
    self._process_download_requests()
    self._ensure_default_chestnut_model()

  def main_thread(self) -> None:
    """Main thread for model management"""
    rk = Ratekeeper(1, print_delay_threshold=None)

    while True:
      try:
        self.sm.update(0)
        self.chestnut_present = self.sm['deviceState'].chestnutPresent
        self.source_models = {source: self.model_fetcher.get_bundles_for_source(source) for source in ModelFetcher.MODEL_SOURCES}
        self.available_models = self.source_models[ModelFetcher.active_source(self.chestnut_present)]
        self.active_bundle = get_active_bundle(self.params, chestnut=self.chestnut_present)

        self._process_selections()

        if self.params.get("ModelManager_ClearCache"):
          self.clear_model_cache()
          self.params.remove("ModelManager_ClearCache")

        self._report_status()
        rk.keep_time()

      except Exception as e:
        cloudlog.exception(f"Error in main thread: {str(e)}")
        rk.keep_time()

  def _protected_model_paths(self, *, repair=None) -> set[Path]:
    # Get list of files used by both slots' selected bundles (either may become
    # the truly active bundle depending on hardware availability)
    model_dir = Path(Paths.model_root())
    protected = set()
    for source in ACTIVE_BUNDLE_KEYS:
      if selected_bundle := get_selected_bundle(self.params, source):
        for model in selected_bundle.models:
          # Only repair the exact bytes expected by the saved standby.
          if source == "qcom" and repair is not None and model.artifact.fileName == repair.fileName and (
              model.artifact.downloadUri.sha256 == repair.downloadUri.sha256):
            continue
          if model.artifact.fileName:
            protected.add((model_dir / model.artifact.fileName).resolve())

    return protected

  def clear_model_cache(self) -> None:
    """Remove unused cache files; keep both selected bundles."""

    # Remove all files except active ones
    model_dir = Paths.model_root()
    try:
      protected = self._protected_model_paths()
      for filename in os.listdir(model_dir):
        if (Path(model_dir) / filename).resolve() not in protected:
          file_path = os.path.join(model_dir, filename)
          if os.path.isfile(file_path):
            os.remove(file_path)
      cloudlog.info("Model cache cleared, keeping active model files")
    except Exception as e:
      cloudlog.exception(f"Error clearing model cache: {str(e)}")

def main():
  ModelManagerSP().main_thread()


if __name__ == "__main__":
  main()
