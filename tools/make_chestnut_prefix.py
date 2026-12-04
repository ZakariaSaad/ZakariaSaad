#!/usr/bin/env python3
"""Reproduce optional Chestnut SPTGPLN1 prefixes from the pinned commaai/openpilot PRs.

Sources: https://github.com/commaai/openpilot/pull/39552 (Warthog) and https://github.com/commaai/openpilot/pull/39490 (Fairy Tale 2).
Use the branch's Python environment with the producer's tinygrad checkout first on PYTHONPATH.

  git clone https://github.com/tinygrad/tinygrad /tmp/producer
  git -C /tmp/producer checkout 9ae5c0bd3d41b172e156ad3298b7be17d9321afe
  PYTHONPATH=/tmp/producer:. python tools/make_chestnut_prefix.py big_driving_tinygrad.pkl MODEL.prefix.gz

The regular target SPTG loader accepts the decompressed prefix followed by the unmodified upstream file.
This tool runs offline. It only unpickles a source file after verifying it against the exact upstream LFS pointer.
"""
import argparse
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import pickle
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import tinygrad
from tinygrad.uop.ops import GroupOp, Ops, exec_alu

from openpilot.sunnypilot.modeld_v2.convert_upstream_pkl import _address, _elf, _patched, _root, _view, decode_dispatches
from openpilot.sunnypilot.modeld_v2.helpers import ALIGNMENT, MAGIC
from openpilot.sunnypilot.models.upstream_chestnut import OPTIONAL_MODELS

PRODUCER = '9ae5c0bd3d41b172e156ad3298b7be17d9321afe'
U8 = 'dtypes.u8'
TARGET = {'device': 'AMD', 'renderer': 'LLVM', 'arch': 'gfx1200', 'interface': 'USB', 'indices': ''}


@dataclass(frozen=True, eq=False)
class Weight:
  nbytes: int
  offset: int


class WeightsUnpickler(pickle.Unpickler):
  """Preserve the original out-of-band buffer offsets without allocating GPU memory."""
  def persistent_load(self, pid):
    size, offset = pid
    return Weight(size, offset)


def evaluate(u, values):
  """Evaluate an integer address expression in the producer's USB kernarg patch loop."""
  if u in values:
    return values[u]
  if u.op is Ops.AFTER:
    return evaluate(u.src[0], values)
  if u.op is Ops.CONST:
    return u.arg
  if u.op in (Ops.CAST, Ops.BITCAST):
    return evaluate(u.src[0], values) % (1 << (8 * u.dtype.itemsize))
  if u.op is Ops.LOAD:
    index = u.src[0]
    table = _root(index)
    if table.op is Ops.BINARY:
      return struct.unpack_from(u.dtype.fmt, table.arg, evaluate(index.src[1], values) * u.dtype.itemsize)[0]
  if u.op in GroupOp.ALU:
    return exec_alu(u.op, u.dtype, [evaluate(source, values) for source in u.src])
  raise ValueError(f'Unexpected address expression {u.op}')


def variables(u):
  if u.op is Ops.AFTER:
    return variables(u.src[0])
  if u.op is Ops.RANGE or (u.op is Ops.LOAD and _root(u.src[0]).op in (Ops.PARAM, Ops.REFPARAM)):
    return {u}
  return set().union(*(variables(source) for source in u.src))


def input_bindings(submit, kernargs):
  """Resolve input-slot addresses in the producer's sub-word and 64-bit USB patches."""
  program = submit.src[0]
  writes = {}

  def token(slot):
    # Both low and high words identify the slot. A whole-buffer binding must reconstruct exactly this address.
    return 0xeffef000_101fe010 + slot * 0x100000030

  for call in program.src[0].toposort():
    if call.op is not Ops.CALL or call.src[0].src[0].arg.name not in ('usb_patch', 'usb_patch_1'):
      continue
    _, _, address, value, _ = call.src
    address_vars, value_vars = variables(address), variables(value)
    slots, ranges, values = set(), [], {}
    patches_kernargs = False
    for var in address_vars | value_vars:
      if var.op is Ops.RANGE:
        ranges.append(var)
        continue
      arg_index = evaluate(var.src[0].src[1], {})
      argument = submit.src[1 + program.arg.params[arg_index].arg.slot]
      assert argument.op is Ops.GETADDR
      base, (offset, _) = _root(argument.src[0]), _view(argument.src[0])
      if var in address_vars and base is kernargs:
        patches_kernargs = True
        values[var] = offset
      if var in value_vars and base.op is Ops.PARAM:
        slots.add(base.arg.slot)
        values[var] = token(base.arg.slot) + offset
    if not patches_kernargs:
      continue
    slot, = slots
    for trip in itertools.product(*(range(r.vmax + 1) for r in ranges)):
      env = values | dict(zip(ranges, trip, strict=True))
      index = evaluate(address, env)
      write = slot, evaluate(value, env).to_bytes(value.dtype.itemsize, 'little')
      previous = writes.setdefault(index, write)
      assert index % 4 == 0 and previous == write

  bound = {}
  for index, (slot, word) in writes.items():
    if index % 8:
      continue
    if len(word) == 4:
      hi_slot, hi = writes[index + 4]
      assert hi_slot == slot
      word += hi
    assert int.from_bytes(word, 'little') == token(slot)
    bound[index] = slot
  return bound


def kernel_descriptors(artifact, payload_base):
  captured = artifact['run'].captured
  submit = captured._linear.src[0].without_after
  topo = list(captured._linear.toposort(enter_calls=True))
  allocs = {u.arg.name: u for u in topo if u.op is Ops.ALLOC and u.arg.name is not None}
  kernargs = allocs['kernargs_compute_0']
  cmd, words = _patched(allocs['cmdbuf_compute_0'], topo)
  _, fixed = _patched(kernargs, topo)
  bindings = input_bindings(submit, kernargs)
  kernels = submit.arg.hcq.kernels
  dispatches = decode_dispatches(cmd, words)
  specs = [(n, artifact['input_specs'][n]) for n in captured.expected_names] + [(None, v) for v in artifact['output_specs'].values()]
  inputs = [{'slot': i, 'name': n, 'dtype': {'uint8': U8, 'float32': 'dtypes.f32'}[dtype], 'numel': math.prod(shape), 'device': device}
            for i, (n, (shape, dtype, device)) in enumerate(specs)]
  assert set(bindings.values()) == set(range(len(inputs)))
  calls, buffers, written, needs_init, kernels_bytes, programs = [], {}, set(), set(), bytearray(), {}
  for (program, arguments, local, grid), kernel in zip(dispatches, kernels, strict=True):
    image_alloc, entry, _ = _address(program)
    if image_alloc not in programs:
      image = _patched(image_alloc, topo)[0]
      rodata = next(r for r in range(0, len(image) - 24, 64) if r + struct.unpack_from('<q', image, r + 16)[0] == entry)
      begin = len(kernels_bytes)
      kernels_bytes.extend(_elf(bytes(image), rodata))
      programs[image_alloc] = [begin, len(kernels_bytes)]
    begin, arg_bytes = _view(arguments.src[0])
    args = []
    for slot in range(begin, begin + arg_bytes, 8):
      if slot in bindings:
        args.append({'input': bindings[slot]})
      elif slot in fixed:
        base, offset, nbytes = _address(fixed[slot])
        buffer_size = nbytes or base.max_numel() * base.dtype.itemsize
        args.append({'buffer': buffers.setdefault(base, len(buffers)), 'offset': offset, 'nbytes': buffer_size, 'dtype': U8})
    outs, ins = kernel[6]
    assert len(args) == max((*ins, *outs)) + 1
    name = re.sub(r'\x1b\[[0-9;]*m', '', kernel[1])
    calls.append({'kind': 'program', 'name': name, 'lib': programs[image_alloc], 'target': TARGET,
                  'signature': [[f'data{i}', i, U8, [arg.get('nbytes', 1)]] for i, arg in enumerate(args)],
                  'global_size': grid, 'local_size': local, 'globals': list(range(len(args))), 'outs': list(outs), 'ins': list(ins), 'args': args})
    needs_init.update(args[i]['buffer'] for i in ins if 'buffer' in args[i] and args[i]['buffer'] not in written)
    written.update(args[i]['buffer'] for i in outs if 'buffer' in args[i])

  described = []
  for u, i in buffers.items():
    buf = {'nbytes': u.max_numel() * u.dtype.itemsize, 'device': 'AMD', 'dtype': U8}
    if i in needs_init:
      assert u.op is Ops.EXTERN and u.arg.name is None
      weight = captured._externs[u.arg.slot - len(inputs)].arg.buffer
      assert weight.nbytes == buf['nbytes']
      buf['init'] = [payload_base + weight.offset, payload_base + weight.offset + weight.nbytes]
    described.append(buf)
  header = {'input_names': captured.expected_names, 'calls': calls, 'returns': {'kind': 'NoneType', 'tensors': []}, 'inputs': inputs, 'buffers': described}
  return header, kernels_bytes


def prefix(artifact, payload_base, source_size):
  header, blob = kernel_descriptors(artifact, payload_base)
  # SPTG metadata and the original out-of-band allocations both start on 256-byte boundaries.
  blob.extend(bytes(-len(blob) % ALIGNMENT))
  metadata_start = len(blob)
  blob.extend(pickle.dumps({k: artifact[k] for k in ('metadata', 'input_specs', 'output_specs')}, protocol=4))
  metadata_end = len(blob)
  blob.extend(bytes(-(len(blob) + payload_base) % ALIGNMENT))
  for buf in header['buffers']:
    if 'init' in buf:
      buf['init'] = [len(blob) + p for p in buf['init']]
  outer = {'parts': [{'key': 'run', 'blob': [0, len(blob) + source_size], 'header': header}], 'extras': [metadata_start, metadata_end]}
  encoded = json.dumps(outer, separators=(',', ':')).encode()
  data = MAGIC + struct.pack('<Q', len(encoded)) + encoded
  return data + bytes(-len(data) % ALIGNMENT) + blob


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('source', type=Path)
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  if subprocess.check_output(['git', '-C', str(Path(tinygrad.__file__).parent), 'rev-parse', 'HEAD'], text=True).strip() != PRODUCER:
    parser.error(f'Use the pickle producer tinygrad {PRODUCER}')
  if args.source.resolve() == args.output.resolve():
    parser.error('Choose a separate output file for the compressed prefix')
  with args.source.open('rb') as source:
    size, digest = os.fstat(source.fileno()).st_size, hashlib.file_digest(source, 'sha256').hexdigest()
    matched = next((model for model in OPTIONAL_MODELS if model.raw_size == size and model.raw_sha256 == digest), None)
    if matched is None:
      parser.error('Input does not match either supported upstream LFS object')
    source.seek(0)
    length, = struct.unpack('<Q', source.read(8))
    artifact = WeightsUnpickler(io.BytesIO(source.read(length))).load()
    result = prefix(artifact, source.tell(), size)
    source.seek(0)
    if hashlib.file_digest(source, lambda: hashlib.sha256(result)).hexdigest() != matched.sha256:
      parser.error('Generated artifact does not match the verified installed SHA-256')
  with args.output.open('wb') as output, gzip.GzipFile(fileobj=output, filename='', mode='wb', compresslevel=9, mtime=0) as compressed:
    compressed.write(result)


if __name__ == '__main__':
  main()
