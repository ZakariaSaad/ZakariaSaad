"""Optional big models alongside the live Chestnut v28 feed."""
import re

from openpilot.sunnypilot.models.upstream_chestnut import OPTIONAL_MODELS


def _bundle(model, index):
  return {
    'index': index, 'short_name': model.name, 'display_name': model.name, 'ref': model.ref,
    'is_20hz': True, 'is_big': True, 'environment': 'development', 'runner': 'tinygrad',
    'minimum_selector_version': '21', 'generation': '12',
    'overrides': {'folder': '2026 Deep RL Models', 'lat': '.0', 'long': '.3'},
    'models': [{'type': 'chunked', 'artifact': {
      'file_name': model.filename, 'download_uri': {'url': model.url, 'sha256': model.sha256},
    }}],
  }


def _name_key(name):
  # The feed appends dates and uses titles such as "Fairy Tale Model v1.1".
  title = re.sub(r'\s*\([a-z]+ \d{1,2}, \d{4}\)$', '', str(name).casefold())
  return ''.join(re.sub(r'\b(?:driving|model)\b|\bv(?=\d)', '', title).split())


def _artifact_hashes(bundle):
  models = bundle.get('models')
  if not isinstance(models, list):
    return
  for entry in models:
    artifact = entry.get('artifact') if isinstance(entry, dict) else None
    uri = artifact.get('download_uri') if isinstance(artifact, dict) else None
    if isinstance(uri, dict) and isinstance(digest := uri.get('sha256'), str) and digest:
      yield digest.lower()


def _same_model(bundle, model):
  return (bundle.get('ref') in (model.ref, model.source_commit) or _name_key(bundle.get('display_name', '')) == _name_key(model.name) or
          any(digest in (model.raw_sha256, model.sha256) for digest in _artifact_hashes(bundle)))


def _compatible(row):
  return row.get('is_big') is True and str(row.get('minimum_selector_version')) == '21'


def chestnut_catalog(params, manifest):
  """Project optional entries over usable feed data, preserving its cache and refresh time."""
  rows = manifest.get('bundles')
  if not isinstance(rows, list):
    return manifest
  official = [row for row in rows if isinstance(row, dict)]
  if not any(_compatible(row) for row in official):
    return manifest
  bundles = rows.copy()
  indices = (row.get('index') for row in official)
  next_index = max((int(i) for i in indices if str(i).isdecimal()), default=-1) + 1
  for model in OPTIONAL_MODELS:
    matches = [b for b in official if _same_model(b, model)]
    if matches:
      # A later official recompile can use a different ref and file. Keep the
      # already selected or queued file until the owner switches away.
      active = params.get('ModelManager_ActiveBundleChestnut') or {}
      pending = params.get('ModelManager_SelectionRequest') or {}
      selected = isinstance(active, dict) and active.get('ref') == model.ref
      queued = isinstance(pending, dict) and (pending.get('source'), pending.get('ref')) == ('chestnut', model.ref)
      # The upstream OOB pickle itself cannot load as a selector artifact.
      # Only an official entry with an installed-format digest can replace ours.
      winner = None
      if not (selected or queued):
        for row in matches:
          hashes = set(_artifact_hashes(row))
          if _compatible(row) and hashes and model.raw_sha256 not in hashes:
            winner = row
            break
      bundles = [b for b in bundles if b not in matches or b is winner]
      if winner is not None:
        continue
    bundles.append(_bundle(model, next_index))
    next_index += 1
  return {**manifest, 'bundles': bundles}
