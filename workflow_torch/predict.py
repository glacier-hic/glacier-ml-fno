#!/usr/bin/env python
"""
workflow_torch/predict.py -- write a trained run's predictions as hydro-evolution files.

For each input production file, the run predicts every event (or --events) from the
event's own tau_0 frame and writes one output file in the same layout, physical units
(glacierfno.inference.FnoPredictor and write_prediction): whatever reads the MUSIC file
reads the prediction, e.g. the freeze-out and hadronization of glacier-contrib's
PyFnoHydro3d.  Frame 0 is the source's; every other frame is the network's, with the
normalization and the vz target undone.  Nothing is clipped unless --v-max or
--vacuum-e-min is given.  An existing output file is refused.

    python predict.py --run runs/larger_check/MV_s2 --checkpoint best \\
        --out-dir out/predictions AuAu_0_10_v1_test_0001.h5 [more files ...]
    # -> out/predictions/AuAu_0_10_v1_test_0001_MV_s2_best.h5

The prediction equals evaluate.py's for the same events batched the same way
(--batch-size, default 2 as the larger check's evaluations).
"""

import argparse
import sys
import time
from pathlib import Path


def _events(spec):
    """'0:5' -> range, '0,3,4' -> list, None -> all."""
    if spec is None:
        return None
    if ':' in spec:
        a, b = spec.split(':')
        return list(range(int(a or 0), int(b)))
    return [int(x) for x in spec.split(',')]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='production .h5 files (local paths)')
    ap.add_argument('--run', required=True,
                    help='training run directory (with checkpoints/) or its checkpoint dir')
    ap.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    ap.add_argument('--train-config', default=None,
                    help='training config (default: checkpoints/config.yaml or train.yaml)')
    ap.add_argument('--out-dir', required=True, help='directory for the prediction files')
    ap.add_argument('--tag', default=None,
                    help='file-name tag (default: <run name>_<checkpoint>)')
    ap.add_argument('--events', default=None, help="source rows: '0:5' or '0,3,4' (default all)")
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--device', default=None, help='default cuda:0 when available')
    ap.add_argument('--v-max', type=float, default=None,
                    help='scale predicted |v| > v_max down to it (default off)')
    ap.add_argument('--vacuum-e-min', type=float, default=None,
                    help='where predicted e < e_min: vx = vy = 0, vz = tanh(eta_s) (default off)')
    ap.add_argument('--h5-key', default='arr')
    args = ap.parse_args(argv)

    from glacierfno.inference import FnoPredictor, write_prediction

    p = FnoPredictor.from_run(args.run, checkpoint=args.checkpoint,
                              train_config=args.train_config, device=args.device,
                              v_max=args.v_max, vacuum_e_min=args.vacuum_e_min, log=print)
    tag = args.tag or f'{p.model_dir.parent.name}_{args.checkpoint}'
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'run:        {p.model_dir}  ({p.settings["model_type"]}, {args.checkpoint})')
    print(f'train cfg:  {p.train_config}')
    print(f'normalizer: {p.normalizer.name}, vz_target {p.normalizer.vz_target}')
    print(f'device:     {p.device}')
    print(f'transforms: velocity_limit {p.v_max}, vacuum_fill {p.vacuum_e_min}')
    outs = [out_dir / f'{Path(f).stem}_{tag}.h5' for f in args.inputs]
    exist = [str(o) for o in outs if o.exists()]
    if exist:
        sys.exit(f'refusing to overwrite: {", ".join(exist)}')
    for f, out in zip(args.inputs, outs):
        t0 = time.time()
        print(f'{f}')
        write_prediction(p, f, out, events=_events(args.events),
                         batch_size=args.batch_size, h5_key=args.h5_key)
        print(f'  done in {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
