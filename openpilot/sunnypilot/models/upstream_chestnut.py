"""Pinned upstream Chestnut models and their selector-format descriptors."""
from dataclasses import dataclass
import gzip
import hashlib
import os
from pathlib import Path


@dataclass(frozen=True)
class UpstreamChestnutModel:
  name: str
  filename: str
  source_commit: str
  raw_sha256: str
  raw_size: int
  sha256: str  # Installed SPTGPLN1 file, after prefixing the source below.

  @property
  def ref(self) -> str:
    return f"commaai:{self.source_commit}"

  @property
  def url(self) -> str:
    archive = "https://huggingface.co/commaai/openpilot-lfs/resolve/7bcd214ea73b5e9d5e43c6b789d97249db98db37"
    return f"{archive}/objects/{self.raw_sha256[:2]}/{self.raw_sha256}"


OPTIONAL_MODELS = (
  UpstreamChestnutModel("Warthog", "driving_warthog_tinygrad.pkl", "8c01fe6b1f05305c05a6bdb9f5f058d642d5d72e",
                        "9160ccee6245e37e6b9c63cc7dcb18b6ee98a1ed205c65e5bf8a258283448389", 764648487,
                        "8811fee727ab958e732449da15ef984dda762ccaf3a7aefff2cb4829ac80ca72"),
  UpstreamChestnutModel("Fairy Tale 2", "driving_fairy_tale_2_tinygrad.pkl", "66bb29396d9e42e5531b9f9bdac3388908810431",
                        "5235c4f41e4066fb78a56c827fd819dee16838c5d235396e6f862dd7eb574cf1", 748018990,
                        "6d648cdb42e6a365094f5d358fa19846500618d4189d2a3e72159dda1b718d42"),
)


def prepare_upstream_model(path: str, url: str, installed_sha256: str) -> None:
  """Prepend the verified model's plain GPU descriptor in the manager's private staging file.

  The descriptor addresses weights inside the original bytes. Installing it this way keeps one model on disk and lets the
  ordinary model loader use its existing warp, state buffers and kernels. The manager checks the final hash before publication.
  """
  model = next((m for m in OPTIONAL_MODELS if url == m.url and installed_sha256 == m.sha256), None)
  if model is None:
    return

  with open(path, 'r+b') as staged:
    if os.fstat(staged.fileno()).st_size != model.raw_size or hashlib.file_digest(staged, 'sha256').hexdigest() != model.raw_sha256:
      raise ValueError(f"Upstream Git LFS size or SHA-256 mismatch for {model.name}")
    descriptor = Path(__file__).with_name('chestnut_descriptors') / f'{model.source_commit}.gz'
    prefix = gzip.decompress(descriptor.read_bytes())
    # Move backwards so a write cannot overwrite source bytes that still need to be copied.
    block_size = 4 * 1024 * 1024
    end = model.raw_size
    while end:
      start = max(0, end - block_size)
      staged.seek(start)
      block = staged.read(end - start)
      if len(block) != end - start:
        raise OSError(f"Incomplete staging file for {model.name}")
      staged.seek(len(prefix) + start)
      staged.write(block)
      end = start
    staged.seek(0)
    staged.write(prefix)
