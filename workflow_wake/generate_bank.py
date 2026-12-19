#!/usr/bin/env python
# ---------------------------------------------------------------------------
# Generate a GLACIER FastHydro wake bank with random jet directions and
# (by default) random start points.
#
# The original bank has the same jet in every event: a 20 GeV gluon from the
# origin along +x (PGun with rapidity 0, phi 0). Here every event gets
#     phi ~ U[0, 2pi)   (PGun <phi>random</phi>: seeded by the shard's XML seed
#                        and the event number)
#     y   ~ U[-2, 2]    (momentum rapidity; PGun <points> "20 y0 20 y1 ...",
#                        event i uses point i, sampled here from the shard seed)
# and, with --vertex ncoll_mc (the default), a start point drawn from the
# event's own MC-Glauber binary collisions (PGun <vertex>sampled</vertex> and
# fasthydro.hard_vertex.mode=ncoll_mc: one collision, uniformly, snapped to the
# nearest grid node, <= 0.16 fm away; t = z = 0). --vertex ncoll smears each
# collision by 0.4 fm first; --vertex origin is the old behaviour (every jet
# from (0,0,0)). Everything else is as in the original bank: pT = 20 GeV gluon,
# AuAu 0-10% tune medium, Matter+LBT, causal liquefier, 10 events per
# shard. The realized direction and start point are in each file's
# shower/initiators (px, py, pz; x, y, z, t), and the sampled points are stored
# next to each shard (<shard>.points.json).
#
# Needs GLACIER (main, or 1.3 and later; an older checkout with FastHydro in
# X-SCAPE's external_packages/js-contrib also works) with PGun's <vertex> option,
# which GLACIER does not have yet: apply patches/xscape_pgun_vertex.patch to
# external/xscape and patches/glacier-contrib_fasthydro_pgun_vertex.patch (it only
# quiets a now-wrong warning) to external/glacier-contrib, then build. Run from the
# activated conda env X-SCAPE was built against (--xscape, --build-dir, --conda-env).
# Do not export HDF5_PLUGIN_PATH from another env into this script: X-SCAPE
# inherits it and its h5py then cannot create the output datasets.
#
# One X-SCAPE process per shard, one worker per GPU. A shard is kept only if
# all its events evolve: FastHydro occasionally diverges (EvolutionDiverged,
# ~30% of shards in the original bank), the shard is then dropped and the
# worker moves on to the next seed, until --n-shards complete shards exist.
#
# Every shard has a DISTINCT XML <Random><seed> (the original bank reused
# 20260919 in every shard; random phi is derived from that seed, so reusing it
# would repeat the phi sequence in every shard).
#
# Usage (train and val use disjoint seed bases and separate directories; the
# random-position bank of docs/README_wake.md):
#   python generate_bank.py --xscape GLACIER/external/xscape --out-dir BANK/val_shards \
#       --n-shards 10 --seed-base 105000000 --gpus 0 0 1 1 --prefix wake_bank_pt20_randpos
#   python merge_shards.py --out BANK/wake_bank_pt20_randpos_val.h5 BANK/val_shards/*_shard*.h5
#   python generate_bank.py --xscape GLACIER/external/xscape --out-dir BANK/train \
#       --n-shards 100 --seed-base 100000000 --gpus 0 0 1 1 --prefix wake_bank_pt20_randpos
# ---------------------------------------------------------------------------

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import time
from multiprocessing import Process
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description='Random-direction wake bank generator')
parser.add_argument('--xscape', default=os.environ.get('GLACIER_XSCAPE'),
                    help="GLACIER's X-SCAPE checkout (default: $GLACIER_XSCAPE)")
parser.add_argument('--build-dir', default='build_gpu', help='its build directory, relative to --xscape')
# X-SCAPE (and pyglacier's pyjetscape_core) are built against a conda env;
# activating it also sets PYTHIA8DATA, without which PGun aborts on an empty
# Pythia particle table.
parser.add_argument('--conda-env', default=os.environ.get('CONDA_DEFAULT_ENV') or 'js_fno',
                    help='conda env X-SCAPE was built against (default: the active one, else js_fno)')
parser.add_argument('--out-dir', required=True)
parser.add_argument('--n-shards', type=int, required=True, help='complete shards to produce')
parser.add_argument('--events-per-shard', type=int, default=10)
parser.add_argument('--seed-base', type=int, required=True)
parser.add_argument('--seed-step', type=int, default=1000003)
parser.add_argument('--pt', type=float, default=20.0)
parser.add_argument('--y-max', type=float, default=2.0, help='rapidity ~ U[-y_max, y_max]')
parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
parser.add_argument('--prefix', default='wake_bank_pt20_randpos')
parser.add_argument('--vertex', default='ncoll_mc', choices=['ncoll_mc', 'ncoll', 'origin'],
                    help='jet start point: a binary collision (ncoll_mc), one smeared by '
                         '0.4 fm (ncoll), or the origin')
parser.add_argument('--max-attempts', type=int, default=None,
                    help='give up after this many shard attempts (default 3 x n-shards)')
args = parser.parse_args()
if not args.xscape:
    parser.error('give --xscape (or set GLACIER_XSCAPE)')

XSCAPE   = Path(args.xscape)
BUILD    = XSCAPE / args.build_dir
# glacier-contrib: external/glacier-contrib next to X-SCAPE from GLACIER 1.3, inside
# X-SCAPE's external_packages/js-contrib before
FH       = next((d for d in (XSCAPE.parent / 'glacier-contrib/contribs/FastHydro',
                             XSCAPE / 'external_packages/js-contrib/contribs/FastHydro')
                 if d.is_dir()), XSCAPE.parent / 'glacier-contrib/contribs/FastHydro')
YAML     = FH / 'config/AuAu_FastHydro_tune_0_10_wake.yaml'
# the PGun block (pT, direction, points, vertex) is replaced per shard, so the 60 GeV
# default of this file does not matter
BASE_XML = FH / 'config/AuAu_FastHydro_tune_0_10_wake.xml'
RUNNER   = FH / 'example/run_two_stage.py'
for p in (BUILD, YAML, BASE_XML, RUNNER):
    if not p.exists():
        parser.error(f'{p} not found')

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
max_attempts = args.max_attempts or 3 * args.n_shards


def shard_xml(seed, points):
    xml = BASE_XML.read_text()
    xml, n = re.subn(r'<seed>\s*\d+\s*</seed>', f'<seed>{seed}</seed>', xml)
    assert n == 1, 'expected one <seed> in the base XML'
    pts = ' '.join(f'{args.pt:g} {y:.6f}' for y in points)
    pgun = (f'<PGun>\n      <name>PGun</name>\n      <pT>{args.pt:g}</pT>\n'
            f'      <phi>random</phi>\n      <points>{pts}</points>\n'
            f'      <vertex>{"origin" if args.vertex == "origin" else "sampled"}</vertex>\n'
            f'    </PGun>')
    xml, n = re.subn(r'<PGun>.*?</PGun>', pgun, xml, flags=re.S)
    assert n == 1, 'expected one <PGun> block in the base XML'
    return xml


def n_complete():
    # the glob also matches shards still being written (*.partial.h5)
    return len([p for p in glob.glob(str(out_dir / f'{args.prefix}_shard*.h5'))
                if not p.endswith('.partial.h5')])


def run_shard(k, gpu):
    """-> True if the shard completed."""
    seed = args.seed_base + k * args.seed_step
    name = f'{args.prefix}_shard{k:03d}'
    final = out_dir / f'{name}.h5'
    if final.exists():
        return True
    rng = np.random.default_rng(seed)
    points = rng.uniform(-args.y_max, args.y_max, args.events_per_shard)
    xml_path = out_dir / f'{name}.xml'
    xml_path.write_text(shard_xml(seed, points))
    partial = out_dir / f'{name}.partial.h5'
    cmd = ['python', str(RUNNER), '--config', str(YAML), '--user-xml', str(xml_path),
           '--main-xml', '../config/jetscape_main.xml', '--hard', 'PGun',
           '--events', str(args.events_per_shard),
           '--set', 'run.device=cuda', '--set', f'run.seed={seed}',
           '--set', 'source.params.tau_delay=1.0',   # frame comes from the XML
           '--set', f'fasthydro.hard_vertex.mode={"centre" if args.vertex == "origin" else args.vertex}',
           '--out', str(partial), '--dump-droplets', str(out_dir / f'{name}.droplets.npz'),
           '--overwrite', '--quiet']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t0 = time.time()
    with open(out_dir / f'{name}.log', 'w') as log:
        shell = (f'source ~/miniconda3/etc/profile.d/conda.sh && conda activate {args.conda_env} && '
                 'exec ' + ' '.join(shlex.quote(c) for c in cmd))
        rc = subprocess.run(['bash', '-c', shell], cwd=BUILD, env=env, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and partial.exists()
    if ok:
        partial.rename(final)
        (out_dir / f'{name}.points.json').write_text(json.dumps(
            {'seed': seed, 'pt': args.pt, 'rapidity': points.tolist(), 'phi': 'random (PGun)',
             'vertex': args.vertex}))
    else:
        partial.unlink(missing_ok=True)
    print(f'[gpu{gpu}] shard {k:03d} seed={seed} rc={rc} {"OK" if ok else "FAILED"} '
          f'{time.time() - t0:.0f}s  (complete: {n_complete()}/{args.n_shards})', flush=True)
    return ok


def worker(w, gpu):
    # worker w takes shard numbers w, w + n_workers, ... so seeds never collide
    nw = len(args.gpus)
    for k in range(w, max_attempts, nw):
        if n_complete() >= args.n_shards:
            break
        run_shard(k, gpu)


print(f'{args.n_shards} shards x {args.events_per_shard} events -> {out_dir}  '
      f'seed_base={args.seed_base}  gpus={args.gpus}  vertex={args.vertex}', flush=True)
procs = [Process(target=worker, args=(w, g)) for w, g in enumerate(args.gpus)]
for p in procs:
    p.start()
for p in procs:
    p.join()
print(f'done: {n_complete()} complete shards in {out_dir}', flush=True)
