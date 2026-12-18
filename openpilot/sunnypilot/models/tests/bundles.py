"""Local selector fixtures use real artifact hashes without loading a GPU model."""
import hashlib
from pathlib import Path

from openpilot.sunnypilot.models.helpers import REQUIRED_JSON_VERSION


def installed_bundle(root, ref):
  path = Path(root) / f'{ref}.pkl'
  data = ref.encode()
  path.write_bytes(data)
  return {'ref': ref, 'runner': 'tinygrad', 'minimumSelectorVersion': REQUIRED_JSON_VERSION,
          'models': [{'type': 'chunked', 'artifact': {'fileName': path.name, 'downloadUri': {'sha256': hashlib.sha256(data).hexdigest()}}}]}
