#!/bin/bash
# Is the FV-vs-MUSIC difference truncation error, or is it something that will not refine away?
#
# The headline comparison runs at ONE resolution, which cannot tell those apart.  This refines
# each discretisation direction SEPARATELY -- transverse dx, longitudinal deta, and the FV time
# step -- on the same physical event, and asks which one the difference actually depends on.
# Refining everything at once could not have separated them, which is why it is done this way.
#
#   ./fvmusic_ladder.sh          # ~45 min; writes a table to stdout
#
# The same seed and the same calibration constant K give the same nucleons on every grid --
# fvmusic_make_ic.py prints Npart/Ncoll, and they must match across rungs or the rungs are
# different events and the ladder means nothing.  Measured answers are in RESULTS_fv_vs_music.md.
set -euo pipefail
export XSCAPE="${XSCAPE:-$HOME/JetScape/X-SCAPE}"
export XSCAPE_BUILD="${XSCAPE_BUILD:-$XSCAPE/build_gpu}"
FNO4D="${FNO4D:-$HOME/FNO4d}"
CONDA_ENV="${CONDA_ENV:-fno_env}"
TAUMAX="${TAUMAX:-2.58}"                 # the window; the difference is ~85% grown by here
WF="$FNO4D/workflow_fastdata"; OUT="$WF/out"; MOUT="$XSCAPE_BUILD/out_fvcmp"
EOSB="$XSCAPE_BUILD/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat"
LAD="${LAD:-$OUT/ladder}"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
export OMP_WAIT_POLICY=passive
mkdir -p "$LAD" "$MOUT"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

say "1. the three initial conditions -- same seed, same K, so the same event on three grids"
cd "$WF"
OMP_NUM_THREADS=8 python fvmusic_make_ic.py --mode glauber \
  --out "$OUT/ic_fvmusic_AuAu_b0.h5" --eos-binary "$EOSB" --overwrite | grep -E "Npart|e_max"
OMP_NUM_THREADS=8 python fvmusic_make_ic.py --mode glauber --nxy 130 --dxy 0.15625 \
  --out "$OUT/ic_fvmusic_AuAu_b0_fineXY.h5" --eos-binary "$EOSB" --overwrite | grep -E "Npart|e_max"
OMP_NUM_THREADS=8 python fvmusic_make_ic.py --mode glauber --neta 66 --deta 0.15625 \
  --out "$OUT/ic_fvmusic_AuAu_b0_eta66.h5" --eos-binary "$EOSB" --overwrite | grep -E "Npart|e_max"

# rung: tag -> IC.  DT reuses L0's MUSIC run and only changes the FV substep.
RUNGS="L0:ic_fvmusic_AuAu_b0.h5 L1:ic_fvmusic_AuAu_b0_fineXY.h5 ETA:ic_fvmusic_AuAu_b0_eta66.h5"

say "2. MUSIC -- SERIAL.  run_music_leg.py keeps one music_input copy per leg and MpiMusic"
echo "   rewrites it in place, so two runs of the same leg at once would clobber each other."
cd "$XSCAPE_BUILD"
for LEG in ideal_eos91 is_eos91; do
  for R in $RUNGS; do
    TAG="${R%%:*}"; IC="${R#*:}"
    echo "   -- $LEG $TAG"
    MUSIC_FORCE_CPU=1 OMP_NUM_THREADS=8 python "$XSCAPE/config/FVvsMUSIC/run_music_leg.py" \
      --leg "$LEG" --tau-max "$TAUMAX" --ic "$OUT/$IC" --out "$MOUT/lad_${LEG}_${TAG}.npz" \
      > "$LAD/music_${LEG}_${TAG}.log" 2>&1
  done
done

say "3. the FV leg on each of MUSIC's grids (parallel -- distinct outputs, no shared state)"
cd "$WF"
for LEG in ideal_eos91 is_eos91; do
  for R in $RUNGS; do
    TAG="${R%%:*}"; IC="${R#*:}"
    OMP_NUM_THREADS=4 python fvmusic_run_fv.py --leg "$LEG" --ic "$OUT/$IC" \
      --music-npz "$MOUT/lad_${LEG}_${TAG}.npz" --out "$LAD/fv_${LEG}_${TAG}.npz" \
      > "$LAD/fv_${LEG}_${TAG}.log" 2>&1 &
  done
  # the time-step rung: L0's grid and L0's MUSIC, half the FV substep
  OMP_NUM_THREADS=4 python fvmusic_run_fv.py --leg "$LEG" --hydro-dtau 0.01 \
    --ic "$OUT/ic_fvmusic_AuAu_b0.h5" --music-npz "$MOUT/lad_${LEG}_L0.npz" \
    --out "$LAD/fv_${LEG}_DT.npz" > "$LAD/fv_${LEG}_DT.log" 2>&1 &
done
wait

say "4. compare each rung"
for LEG in ideal_eos91 is_eos91; do
  for R in $RUNGS "DT:ic_fvmusic_AuAu_b0.h5"; do
    TAG="${R%%:*}"; IC="${R#*:}"
    M="$MOUT/lad_${LEG}_${TAG}.npz"; [ "$TAG" = DT ] && M="$MOUT/lad_${LEG}_L0.npz"
    OMP_NUM_THREADS=4 python fvmusic_compare.py --fv "$LAD/fv_${LEG}_${TAG}.npz" \
      --music "$M" --ic "$OUT/$IC" > "$LAD/cmp_${LEG}_${TAG}.txt" 2>&1 || true
  done
done

say "5. the answer"
python - "$LAD" <<'PY'
import sys, os
d = sys.argv[1]
def rel(p):
    for ln in open(p):
        if "rel L2, fluid cells" in ln:
            return float(ln.split(":")[1])
rows = [("baseline  dx .3125  deta .3125  dtau .02", "L0"),
        ("transverse dx halved", "L1"),
        ("longitudinal deta halved", "ETA"),
        ("FV dtau halved", "DT")]
print(f"{'':<42}{'ideal_eos91':>24}{'is_eos91':>24}")
print(f"{'variant':<42}{'relL2':>13}{'vs base':>11}{'relL2':>13}{'vs base':>11}")
base = {}
for name, tag in rows:
    line = f"{name:<42}"
    for leg in ("ideal_eos91", "is_eos91"):
        p = os.path.join(d, f"cmp_{leg}_{tag}.txt")
        try:
            v = rel(p); base.setdefault(leg, v)
            line += f"{v:13.4e}{v/base[leg]:11.3f}"
        except Exception:
            line += f"{'--':>13}{'--':>11}"
    print(line)
print("\nA ratio near 1 means refining that direction does not move the disagreement.")
PY
