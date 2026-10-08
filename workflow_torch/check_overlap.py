#!/usr/bin/env python
# ---------------------------------------------------------------------------
# workflow_torch/check_overlap.py — are two data sets the same collisions?
#
# Usage:
#   python check_overlap.py FILE...                          # repeats inside FILEs
#   python check_overlap.py FILE... --against FILE...        # FILEs vs a training set
#   python check_overlap.py FILE... --manifest RUN/checkpoints/data_manifest.json
#   python check_overlap.py FILE... --h5-key arr_bg          # the background leg
#   python check_overlap.py FILE... --h5-key both            # both legs, as rows
#
# Every event is fingerprinted by loc_libs/data/fingerprint.py: its first stored frame
# (identical initial condition = the same collision on the same grid) and, where the file
# records one, the generator seed (FastHydro diag/seed; X-SCAPE prod + prod_seed + event),
# which survives another output grid.  Data sets made with the same seeds repeat each
# other; training on one and testing on the other scores memorised events.
#
# Rows that share a background by design -- the jet legs on one reused background
# (diag/bg_id), both legs of an event under --h5-key both -- match each other and are
# counted apart; they are not repeats.
#
# Exit status: 0 no overlap, 1 overlap (or repeats inside FILEs), 2 usage error, so it can
# guard a training or evaluation script.  Fingerprints are cached per file
# ($FNO4D_KEY_CACHE, default ~/.cache/fno4d/event_keys), so the second run is instant.
# ---------------------------------------------------------------------------

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'loc_libs'))
from data.fingerprint import (h5_rows, row_keys, duplicates, overlap, format_rows,  # noqa: E402
                              read_manifest, manifest_keys)
from read_3d_hdf5 import MultiH5Array                                                # noqa: E402


def _entries(paths, h5_key, unique_bg, groups=None):
    '''Fingerprints of the rows of `paths`; with a list `groups`, appends every row's
    background group (MultiH5Array.row_groups, unique over the files) to it.'''
    for p in paths:
        if not os.path.exists(p):
            sys.exit(f"check_overlap.py: {p}: not found")
    rows = []
    for p in paths:                        # per file: files may differ in shape
        rows += h5_rows([p], h5_key=h5_key, unique_bg=unique_bg)
        if groups is not None:
            g = MultiH5Array([p], key=h5_key, unique_bg=unique_bg).row_groups()
            off = max(groups) + 1 if groups else 0
            groups.extend(int(x) + off for x in g)
    return row_keys(rows, h5_key, progress=print)


def _per_file(pairs, entries):
    return Counter(os.path.basename(entries[i]['file']) for i, _ in pairs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__ or 'check_overlap.py')
    ap.add_argument('files', nargs='+', help='HDF5 files to check (e.g. a test set)')
    ap.add_argument('--against', nargs='+', default=[], metavar='FILE',
                    help='HDF5 files to compare with (e.g. the training files)')
    ap.add_argument('--manifest', action='append', default=[], metavar='JSON',
                    help="a run's data_manifest.json (train.py writes it next to the "
                         "checkpoints); compares with its train and val rows. Repeatable")
    ap.add_argument('--h5-key', default='arr', dest='h5_key',
                    help="evolution dataset: 'arr' (default), 'arr_bg' or 'both'")
    ap.add_argument('--unique-bg', action='store_true', dest='unique_bg',
                    help='drop reused backgrounds (as unique_bg: true in a training config)')
    a = ap.parse_args(argv)

    ubg = True if a.unique_bg else None
    design = []
    ents = _entries(a.files, a.h5_key, ubg, design)
    print(f"{len(ents)} events in {len(a.files)} file(s), key '{a.h5_key}'")
    status = 0

    groups = duplicates(ents)
    shared = [g for g in groups if len({design[i] for i in g}) == 1]
    groups = [g for g in groups if len({design[i] for i in g}) > 1]
    if shared:
        print(f"\n{len(shared)} background(s) shared by several rows by design (hydro reuse "
              f"or both legs of an event), {sum(map(len, shared))} rows: not repeats")
    if groups:
        status = 1
        n_extra = sum(len(g) - 1 for g in groups)
        print(f"\nREPEATED inside these files: {len(groups)} collision(s), {n_extra} extra "
              "copies")
        pairs = [(g[j], g[0]) for g in groups for j in range(1, len(g))]
        for line in format_rows(pairs, ents, ents):
            print(line)
    else:
        print("\nno collision appears twice inside these files")

    refs = []
    if a.against:
        refs.append(("--against files", _entries(a.against, a.h5_key, ubg)))
    for m in a.manifest:
        doc = read_manifest(m)
        for split in ("train", "val"):
            refs.append((f"{m} [{split}]", manifest_keys(doc, split)))
    for name, ref in refs:
        pairs = overlap(ents, ref)
        print(f"\nvs {name} ({len(ref)} events): "
              + (f"{len(pairs)} of {len(ents)} events are the SAME collision" if pairs
                 else "no overlap"))
        if pairs:
            status = 1
            for f, c in sorted(_per_file(pairs, ents).items()):
                print(f"    {f}: {c} event(s)")
            for line in format_rows(pairs, ents, ref):
                print(line)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
