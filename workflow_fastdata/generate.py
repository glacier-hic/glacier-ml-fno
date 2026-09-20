#!/usr/bin/env python
"""Generate hydro evolutions in the FNO4d training format.

    python generate.py --config config.yaml
    python generate.py --config config_dAu_jet.yaml --device mps --nevents 5
    python generate.py --config config.yaml --dry-run

MC-Glauber initial state -> structure-preserving Milne FV hydro (+ optional X-SCAPE
CausalLiquefier jet source) -> arr (energy_density, vx, vy, vz) + source/S.

The output `arr` is the SINGLE evolution with the source already in it; the source itself is kept
separately in the `source/` group.  See README_FastData.md.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loc_libs"))

import fast_data
from fast_data import config as fd_config
from fast_data import driver


def _shard(text):
    try:
        i, n = text.split("/")
        i, n = int(i), int(n)
        if not (0 <= i < n):
            raise ValueError
        return i, n
    except Exception:
        raise argparse.ArgumentTypeError(f"--shard wants I/N with 0 <= I < N (got {text!r})")


def build_parser():
    ap = argparse.ArgumentParser(
        prog="generate.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml", help="YAML config (default: config.yaml)")
    ap.add_argument("--set", dest="overrides", action="append", metavar="KEY=VALUE", default=[],
                    help="dotted-path override, repeatable; the path must already exist "
                         "(e.g. --set run.nevents=4)")
    ap.add_argument("--out", help="shortcut for --set run.out=...")
    ap.add_argument("--nevents", type=int, help="shortcut for --set run.nevents=...")
    ap.add_argument("--seed", type=int, help="shortcut for --set run.seed=...")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"],
                    help="shortcut for --set run.device=... (mps implies float32)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile primitive_recovery (shortcut for --set run.compile=true); "
                         "~2.7x/event at steady state, but results are NOT bit-identical and it "
                         "only pays from ~8 events on a cold Inductor cache")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    ap.add_argument("--no-source", action="store_true",
                    help="background-only run (shortcut for --set source.enabled=false)")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve and validate, print the derived grid/tau axis/size, write nothing")
    ap.add_argument("--print-config", action="store_true", help="dump the resolved config and exit")
    ap.add_argument("--shard", type=_shard, metavar="I/N",
                    help="generate only shard I of N (contiguous events, independently valid)")
    ap.add_argument("--resume", action="store_true", help="continue an incomplete output file")
    ap.add_argument("--selftest", action="store_true",
                    help="run the promoted solver and Glauber self-tests and exit")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.selftest:
        ok = fast_data.fv.run_selftests()
        fast_data.glauber._selftest()
        return 0 if ok else 1

    ov = list(args.overrides)
    if args.out is not None:
        ov.append(f"run.out={args.out}")
    if args.nevents is not None:
        ov.append(f"run.nevents={args.nevents}")
    if args.seed is not None:
        ov.append(f"run.seed={args.seed}")
    if args.device is not None:
        ov.append(f"run.device={args.device}")
        if args.device == "mps":
            ov.append("run.dtype=float32")
    if args.compile:
        ov.append("run.compile=true")
    if args.overwrite:
        ov.append("run.overwrite=true")
    if args.no_source:
        ov.append("source.enabled=false")

    try:
        cfg = fd_config.load_config(args.config, ov)
    except fd_config.ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2

    if args.print_config:
        import yaml
        print(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")},
                             sort_keys=False, default_flow_style=False))
        return 0

    log = print
    if cfg["run"]["log"] and not args.dry_run:
        os.makedirs(cfg["run"]["odir"], exist_ok=True)
        logfile = open(os.path.join(cfg["run"]["odir"], "generate.log"), "a")

        def log(*a):                                    # noqa: E306 - tee to stdout and the log
            msg = " ".join(str(x) for x in a)
            print(msg)
            logfile.write(msg + "\n")
            logfile.flush()

    log(f"fast_data generate: config={args.config}")
    for section in ("run", "grid", "time", "initial_state", "eos", "transport", "source", "output"):
        log(f"  {section}: {cfg[section]}")

    try:
        driver.run(cfg, log=log, shard=args.shard, resume=args.resume, dry_run=args.dry_run)
    except fd_config.ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
