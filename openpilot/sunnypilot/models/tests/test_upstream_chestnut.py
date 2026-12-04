from dataclasses import replace
import gzip
import hashlib
from pathlib import Path

import pytest

from openpilot.sunnypilot.models import upstream_chestnut as upstream


@pytest.mark.parametrize('model', upstream.OPTIONAL_MODELS, ids=lambda model: model.name)
def test_descriptor_keeps_all_source_bytes(tmp_path, monkeypatch, model):
  # Cross a copy-block boundary with non-repeating bytes near both ends.
  source = hashlib.shake_256(b'model').digest(4 * 1024 * 1024 + 19)
  prefix = gzip.decompress((Path(upstream.__file__).with_name('chestnut_descriptors') / f'{model.source_commit}.gz').read_bytes())
  assert prefix.startswith(b'SPTGPLN1')
  model = replace(model, raw_sha256=hashlib.sha256(source).hexdigest(), raw_size=len(source),
                  sha256=hashlib.sha256(prefix + source).hexdigest())
  monkeypatch.setattr(upstream, 'OPTIONAL_MODELS', (model,))
  path = tmp_path / 'staging.part'
  path.write_bytes(source)
  upstream.prepare_upstream_model(str(path), model.url, model.sha256)
  assert path.read_bytes() == prefix + source


@pytest.mark.parametrize('payload', [b'bad', b'good length, wrong bytes'])
def test_source_integrity_checked_before_preparation(tmp_path, monkeypatch, payload):
  model = replace(upstream.OPTIONAL_MODELS[0], raw_size=len(b'good length, wrong bytes'))
  monkeypatch.setattr(upstream, 'OPTIONAL_MODELS', (model,))
  path = tmp_path / 'staging.part'
  path.write_bytes(payload)
  with pytest.raises(ValueError, match='Upstream Git LFS'):
    upstream.prepare_upstream_model(str(path), model.url, model.sha256)
  assert path.read_bytes() == payload


def test_ordinary_catalog_artifacts_bypass_preparation():
  model = upstream.OPTIONAL_MODELS[0]
  upstream.prepare_upstream_model('unused', model.url, model.raw_sha256)
  upstream.prepare_upstream_model('unused', 'https://another-source.example/model', model.sha256)
