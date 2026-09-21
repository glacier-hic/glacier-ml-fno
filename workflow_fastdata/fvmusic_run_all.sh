#!/usr/bin/env bash
# Reproduce the FV-solver vs MUSIC comparison end to end.
# Full documentation, including prerequisites and troubleshooting:
#   FNO4d/README_fv_vs_music.md
#
#   ./fvmusic_run_all.sh              # everything
#   ./fvmusic_run_all.sh gate         # stop after the IC round-trip gate
#   ./fvmusic_run_all.sh ladder       # everything + the grid-resolution ladder
#
# Override any of these from the environment:
export XSCAPE="${XSCAPE:-$HOME/JetScape/X-SCAPE}"
# The build tree is not always build_gpu.  run_music_leg.py reads XSCAPE_BUILD too.
export XSCAPE_BUILD="${XSCAPE_BUILD:-$XSCAPE/build_gpu}"
export FNO4D="${FNO4D:-$HOME/FNO4d}"
CONDA_ENV="${CONDA_ENV:-fno_env}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

set -euo pipefail
MODE="${1:-all}"
WF="$FNO4D/workflow_fastdata"
OUT="$WF/out"                                  # gitignored
MOUT="$XSCAPE_BUILD/out_fvcmp"
EOSB="$XSCAPE_BUILD/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat"
IC="$OUT/ic_fvmusic_AuAu_b0.h5"
ICP="$OUT/ic_fvmusic_probe.h5"
LEGS=(ideal_conformal ideal_eos91 is_eos91)
# Freeze-out tau per leg: the last frame whose peak T is still >= 150 MeV, measured.
# fv_vs_music.ipynb derives these from each run's stored T_max instead of hardcoding.
# (A case statement, not an associative array: macOS ships bash 3.2, which has none.)
tau_fo_for() {
  case "$1" in
    ideal_conformal) echo 4.68 ;;
    ideal_eos91)     echo 8.78 ;;
    is_eos91)        echo 8.58 ;;
    *) die "no freeze-out tau recorded for leg $1" ;;
  esac
}

# MUSIC_FORCE_CPU: this is a numerics comparison, so measure MUSIC's algorithm and not the
# fp32 GPU path.  (For the ideal legs advance.cpp:333 disables the GPU anyway.)
# OMP_WAIT_POLICY=passive: without it idle OpenMP threads spin and inflate CPU time.
MUSICENV=(env MUSIC_FORCE_CPU=1 OMP_WAIT_POLICY=passive OMP_NUM_THREADS="$OMP_NUM_THREADS")

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mFAILED: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 0. preflight
say "0. preflight"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python - <<'PY' || die "preflight"
import os, sys, importlib.util
X, F = os.environ["XSCAPE"], os.environ["FNO4D"]
B = os.environ["XSCAPE_BUILD"]
print(f"  build tree: {B}")
ok = True
def chk(label, cond, hint=""):
    global ok
    ok &= bool(cond)
    print(f"  {'ok     ' if cond else 'MISSING'} {label}" + ("" if cond else f"   -> {hint}"))
chk("MUSIChydro (standalone, for the EoS dump)",
    os.path.exists(f"{B}/external_packages/music4gpu/src/MUSIChydro"),
    f"cmake --build {B}")
chk("music_input in the build tree", os.path.exists(f"{B}/music_input"))
chk("EOS 91 table",
    os.path.exists(f"{B}/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat"),
    f"cd {B}/EOS && bash download_hotQCD.sh SMASH_binary .")
sys.path.insert(0, f"{X}/external_packages/js-contrib/contribs/PyJetscape/python")
try:
    import jetscape
    chk("pyjetscape_core importable", True)
    chk("InitialState trampoline", hasattr(jetscape.InitialState,
                                           "set_entropy_density_from_numpy"))
    chk("MpiMusic.get_native_evolution_numpy",
        hasattr(jetscape.MpiMusic, "get_native_evolution_numpy"))
except Exception as e:
    chk(f"pyjetscape_core importable ({e})", False,
        f"cmake --build {B} --target pyjetscape_core")
for m in ("numpy", "h5py", "torch", "matplotlib"):
    chk(f"python: {m}", importlib.util.find_spec(m) is not None)
sys.exit(0 if ok else 1)
PY

mkdir -p "$OUT" "$MOUT"

# ------------------------------------------------- 1. MUSIC's own EoS, dumped
say "1. dump the EoS MUSIC actually uses (running_mode 71)"
CHECK="$XSCAPE_BUILD/check_EoS_91_PST.dat"
if [ ! -f "$CHECK" ]; then
  ( cd "$XSCAPE_BUILD" \
    && sed -e 's/^mode 2/mode 71/' -e 's/^EOS_to_use .*/EOS_to_use 91/' \
           music_input > /tmp/fvmusic_eoscheck.input \
    && ./external_packages/music4gpu/src/MUSIChydro /tmp/fvmusic_eoscheck.input > /dev/null )
fi
[ -f "$CHECK" ] || die "no $CHECK"

say "2. the EoS floor -- how far apart are the two interpolants?"
( cd "$WF" && python fvmusic_eos_check.py --music-check "$CHECK" --eos-binary "$EOSB" \
    --plot "$OUT/fvmusic_eos_check.png" ) || true   # advisory: nonzero exit means above --tol

# ------------------------------------------------------- 3. the shared ICs
say "3. the shared initial conditions"
( cd "$WF" \
  && python fvmusic_make_ic.py --mode glauber --out "$IC"  --eos-binary "$EOSB" --overwrite \
  && python fvmusic_make_ic.py --mode probe   --out "$ICP" --eos-binary "$EOSB" --overwrite )

# ------------------------------------------- 4. THE GATE: does the IC arrive intact?
say "4. GATE -- asymmetric probe through MUSIC, frame 0 must reproduce the input"
( cd "$XSCAPE_BUILD" \
  && "${MUSICENV[@]}" python "$XSCAPE/config/FVvsMUSIC/run_music_leg.py" \
       --leg ideal_conformal --probe --ic "$ICP" --out "$MOUT/music_probe.npz" ) \
  || die "the IC round-trip gate did not pass -- nothing downstream is meaningful"

if [ "$MODE" = "gate" ]; then say "stopping after the gate, as asked"; exit 0; fi

# ------------------------------------------------------------- 5. the three legs
for leg in "${LEGS[@]}"; do
  say "5.$leg -- MUSIC"
  ( cd "$XSCAPE_BUILD" \
    && "${MUSICENV[@]}" python "$XSCAPE/config/FVvsMUSIC/run_music_leg.py" \
         --leg "$leg" --ic "$IC" --out "$MOUT/music_$leg.npz" \
       > "$MOUT/leg_$leg.log" 2>&1 ) || { tail -20 "$MOUT/leg_$leg.log"; die "MUSIC $leg"; }
  grep -E "Number of source terms|Total E sources" "$MOUT/leg_$leg.log" | tail -2

  say "5.$leg -- FV solver (on MUSIC's own tau grid and substep)"
  ( cd "$WF" && OMP_NUM_THREADS="$OMP_NUM_THREADS" python fvmusic_run_fv.py \
      --leg "$leg" --ic "$IC" --music-npz "$MOUT/music_$leg.npz" \
      --out "$OUT/fv_$leg.npz" > "$OUT/fv_$leg.log" 2>&1 ) \
    || { tail -20 "$OUT/fv_$leg.log"; die "FV $leg"; }
  tail -4 "$OUT/fv_$leg.log"
done

# ------------------------------------------------------------------ 6. compare
for leg in "${LEGS[@]}"; do
  tfo=$(tau_fo_for "$leg")
  say "6.$leg -- compare (up to freeze-out, tau <= $tfo)"
  ( cd "$WF" && python fvmusic_compare.py --fv "$OUT/fv_$leg.npz" \
      --music "$MOUT/music_$leg.npz" --ic "$IC" --tau-max "$tfo" \
      --plot "$OUT/fvmusic_$leg.png" )
done

# ------------------------------------------------- 7. optional resolution ladder
if [ "$MODE" = "ladder" ]; then
  say "7. grid ladder (leg 1 only, short tau window)"
  # --nxy/--dxy and --neta/--deta override the shipped 65x65x33 at 0.3125 fm.
  # run_music_leg.py takes the geometry from the IC file, so no XML edit is needed.
  for v in "eta66:--neta 66 --deta 0.15625" "wide:--neta 66 --deta 0.3125" \
           "fineXY:--nxy 130 --dxy 0.15625"; do
    tag="${v%%:*}"; args="${v#*:}"
    ( cd "$WF" && python fvmusic_make_ic.py --mode glauber $args \
        --out "$OUT/ic_fvmusic_AuAu_b0_$tag.h5" --eos-binary "$EOSB" --overwrite )
    ( cd "$XSCAPE_BUILD" && "${MUSICENV[@]}" python "$XSCAPE/config/FVvsMUSIC/run_music_leg.py" \
        --leg ideal_conformal --tau-max 1.0 --ic "$OUT/ic_fvmusic_AuAu_b0_$tag.h5" \
        --out "$MOUT/music_ideal_conformal_$tag.npz" > "$MOUT/leg_ladder_$tag.log" 2>&1 )
    ( cd "$WF" && python fvmusic_run_fv.py --leg ideal_conformal \
        --ic "$OUT/ic_fvmusic_AuAu_b0_$tag.h5" \
        --music-npz "$MOUT/music_ideal_conformal_$tag.npz" \
        --out "$OUT/fv_ideal_conformal_$tag.npz" > "$OUT/fv_ladder_$tag.log" 2>&1 )
    ( cd "$WF" && python fvmusic_compare.py --fv "$OUT/fv_ideal_conformal_$tag.npz" \
        --music "$MOUT/music_ideal_conformal_$tag.npz" \
        --ic "$OUT/ic_fvmusic_AuAu_b0_$tag.h5" | grep -E "rel L2, fluid|drift over" )
  done
fi

say "done.  Open the notebook for the figures:  cd $WF && jupyter lab fv_vs_music.ipynb"
