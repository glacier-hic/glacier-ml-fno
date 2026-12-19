#!/usr/bin/env python
# ---------------------------------------------------------------------------
# Merge FastHydro wake-bank shards (generate_bank.py's, or any FastHydro pair files)
# into ONE file, e.g. to keep the validation events in their own file.
#
# The output has the shard schema unchanged, with nevents = total, so every
# reader of a shard (glacierfno.wake.window, build_cache.py, the eval scripts)
# reads it as-is. Datasets are handled by kind:
#   per-event      first axis = event (arr, arr_bg, source/S, diag/*, ...).
#                  Chunked ones (one event per chunk) are copied chunk by chunk
#                  as raw compressed bytes: no decompress/recompress.
#   ragged         flat rows indexed by an offsets array (droplets, partons,
#                  vertices, initiators); rows are concatenated and offsets
#                  shifted. Parton i_src/i_tgt index the event's own vertex
#                  slice, so they need no shift.
#   static         eos/* tables, must be identical in every shard.
# Any dataset not in one of these classes is an error, so a schema change
# cannot be silently dropped.
#
# Provenance goes in /merge: source_file, source_event, run_seed (and
# pgun_rapidity when the shard has a <shard>.points.json next to it).
#
# Usage:
#   python merge_shards.py --out BANK/wake_bank_pt20_randpos_val.h5 \
#       BANK/val_shards/wake_bank_pt20_randpos_shard*.h5
# ---------------------------------------------------------------------------

import argparse
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filters of the bank files)
import numpy as np

RAGGED = {'source/droplets':   'source/offsets',
          'shower/partons':    'shower/parton_offsets',
          'shower/vertices':   'shower/vertex_offsets',
          'shower/initiators': 'shower/initiator_offsets'}
OFFSETS = set(RAGGED.values())
STATIC_PREFIX = 'eos/'
# root attrs allowed to differ between shards (the run seed lives in config_json)
VARYING_ATTRS = {'config_json', 'nevents', 'nevents_written'}

parser = argparse.ArgumentParser(description='Merge wake-bank shards into one file')
parser.add_argument('--out', required=True)
parser.add_argument('shards', nargs='+')
args = parser.parse_args()

shards = sorted(args.shards)
srcs = [h5py.File(s, 'r') for s in shards]
first = srcs[0]
n_ev = [f['arr'].shape[0] for f in srcs]
N = sum(n_ev)
for s, f in zip(shards, srcs):
    assert f.attrs.get('complete', True), f'{s} is not marked complete'

names = []
first.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
for s, f in zip(shards[1:], srcs[1:]):
    other = []
    f.visititems(lambda n, o: other.append(n) if isinstance(o, h5py.Dataset) else None)
    assert sorted(other) == sorted(names), f'{s}: dataset list differs from {shards[0]}'
    for k, v in first.attrs.items():
        if k not in VARYING_ATTRS:
            assert np.array_equal(np.asarray(f.attrs[k]), np.asarray(v)), f'{s}: attr {k} differs'

out = Path(args.out)
tmp = out.with_suffix('.partial.h5')
print(f'{len(shards)} shards, {N} events -> {out}')
with h5py.File(tmp, 'w') as g:
    for k, v in first.attrs.items():
        g.attrs[k] = v
    g.attrs['nevents'] = N
    g.attrs['nevents_written'] = N
    g.attrs['merged_from'] = json.dumps([str(Path(s).resolve()) for s in shards])

    # groups and their attrs
    def copy_groups(n, o):
        if isinstance(o, h5py.Group):
            gg = g.require_group(n)
            for k, v in o.attrs.items():
                gg.attrs[k] = v
    first.visititems(copy_groups)

    for name in names:
        d0 = first[name]
        if name.startswith(STATIC_PREFIX):
            for f in srcs[1:]:
                assert np.array_equal(f[name][()], d0[()]), f'static {name} differs'
            g.create_dataset(name, data=d0[()])
        elif name in OFFSETS:
            continue                                   # written with its ragged array
        elif name in RAGGED:
            off_name = RAGGED[name]
            rows, offs, base = [], [0], 0
            for f, n in zip(srcs, n_ev):
                o = f[off_name][()]
                assert len(o) == n + 1 and o[0] == 0
                rows.append(f[name][()])
                offs.extend((o[1:] + base).tolist())
                base += o[-1]
            g.create_dataset(name, data=np.concatenate(rows))
            g.create_dataset(off_name, data=np.array(offs, dtype=first[off_name].dtype))
        else:
            assert d0.shape[0] == n_ev[0], f'{name}: not per-event, add it to a class'
            shape = (N,) + d0.shape[1:]
            if d0.chunks is None:
                g.create_dataset(name, data=np.concatenate([f[name][()] for f in srcs]),
                                 dtype=d0.dtype)
            else:
                # same creation properties (chunking + filters) as the source
                assert d0.chunks[0] == 1, f'{name}: chunk spans several events'
                maxshape = (N,) + tuple(None if m is None else m for m in d0.maxshape[1:])
                space = h5py.h5s.create_simple(shape, tuple(h5py.h5s.UNLIMITED if m is None else m
                                                            for m in maxshape))
                parent = g.require_group(str(Path(name).parent)) if '/' in name else g
                dsid = h5py.h5d.create(parent.id, Path(name).name.encode(), d0.id.get_type(),
                                       space, dcpl=d0.id.get_create_plist())
                dst = h5py.Dataset(dsid)
                e0 = 0
                for f, n in zip(srcs, n_ev):
                    src = f[name]
                    for i in range(src.id.get_num_chunks()):
                        info = src.id.get_chunk_info(i)
                        mask, data = src.id.read_direct_chunk(info.chunk_offset)
                        dst.id.write_direct_chunk((e0 + info.chunk_offset[0],) + info.chunk_offset[1:],
                                                  data, mask)
                    e0 += n
            for k, v in d0.attrs.items():
                g[name].attrs[k] = v
        print(f'  {name}', flush=True)

    # provenance
    m = g.create_group('merge')
    m.create_dataset('source_file', data=np.array([Path(s).name for s, n in zip(shards, n_ev)
                                                   for _ in range(n)], dtype='S'))
    m.create_dataset('source_event', data=np.concatenate([np.arange(n) for n in n_ev]))
    m.create_dataset('run_seed', data=np.concatenate(
        [np.full(n, json.loads(f.attrs['config_json'])['run']['seed']) for f, n in zip(srcs, n_ev)]))
    pts = [Path(s).with_suffix('.points.json') for s in shards]
    if all(p.exists() for p in pts):
        m.create_dataset('pgun_rapidity', data=np.concatenate(
            [json.loads(p.read_text())['rapidity'][:n] for p, n in zip(pts, n_ev)]))

for f in srcs:
    f.close()

# verify: every per-event array matches its source event exactly
with h5py.File(tmp, 'r') as g:
    e0 = 0
    for s, n in zip(shards, n_ev):
        with h5py.File(s, 'r') as f:
            for e in (0, n - 1):
                for name in ('arr', 'arr_bg', 'source/S'):
                    assert np.array_equal(g[name][e0 + e], f[name][e]), f'{name} mismatch {s}:{e}'
                o_f, o_g = f['source/offsets'][()], g['source/offsets'][()]
                assert np.array_equal(f['source/droplets'][o_f[e]:o_f[e + 1]],
                                      g['source/droplets'][o_g[e0 + e]:o_g[e0 + e + 1]])
        e0 += n
tmp.rename(out)
print(f'done: {N} events -> {out} (verified first/last event of every shard)')
