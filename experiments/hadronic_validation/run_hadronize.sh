#!/bin/bash
# Hadronic validation, step 2: MUSIC's test files and the predictions through the same
# freeze-out and hadronization (glacier-contrib PyFnoHydro3d, example/hadronize_evolution.py:
# SurfaceFinder at T_sw = 150 MeV -> iSS with OVERSAMPLE samples and decays, plus the smooth
# Cooper-Frye pass), one folder per source, the sources in parallel.  An existing output file
# stops its source (the contrib refuses to overwrite): remove a folder to redo it.
#
#   bash experiments/hadronic_validation/run_hadronize.sh
#   SOURCES="MUSIC MV_s2" OVERSAMPLE=200 bash experiments/hadronic_validation/run_hadronize.sh
#
# SAMPLING=uncorrelated (default) passes --uncorrelated-sampling: iSS's conventional sampling, as
# every hadron file of this validation so far (MUSIC and the models must match).  SAMPLING=production
# follows the production's hadronize.xml (correlated since glacier-contrib #122 / GLACIER main).
set -u
CONTRIB=${CONTRIB:-$HOME/Glacier/glacier-contrib}          # a glacier-contrib clone
TEST_DIR=${TEST_DIR:-$HOME/prod/hydro/AuAu_0_10_v1/test}
PRED=${PRED:-$HOME/Glacier/hadronic_validation/predictions}
OUT=${OUT:-$HOME/Glacier/hadronic_validation/hadrons_a5}
SOURCES=${SOURCES:-"MUSIC B0_s2 MV_s2 MV_s1"}             # MUSIC, or a run name
CHECKPOINT=${CHECKPOINT:-best}
OVERSAMPLE=${OVERSAMPLE:-100}
THREADS=${THREADS:-5}                                      # per source
SAMPLING=${SAMPLING:-uncorrelated}                         # or production
case $SAMPLING in uncorrelated) SAMPLE_ARGS=(--uncorrelated-sampling);; production) SAMPLE_ARGS=();;
  *) echo "SAMPLING=$SAMPLING: uncorrelated or production"; exit 1;; esac
PYTHON=${PYTHON:-python}
EX=$CONTRIB/contribs/PyFnoHydro3d/example/hadronize_evolution.py
[ -f "$EX" ] || { echo "no $EX: set CONTRIB"; exit 1; }

mkdir -p "$OUT"
cd /tmp
for src in $SOURCES; do
  if [ "$src" = MUSIC ]; then
    files=("$TEST_DIR"/*.h5)
  else
    files=()
    for f in "$TEST_DIR"/*.h5; do files+=("$PRED/$(basename "$f" .h5)_${src}_${CHECKPOINT}.h5"); done
  fi
  for f in "${files[@]}"; do [ -e "$f" ] || { echo "$src: missing $f (run_predict.sh)"; exit 1; }; done
  (
    echo "== $src start $(date +%H:%M:%S)"
    OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
      "$PYTHON" "$EX" "${files[@]}" --oversample "$OVERSAMPLE" --out-dir "$OUT/$src" "${SAMPLE_ARGS[@]}" \
      > "$OUT/$src.log" 2>&1
    echo "== $src exit $? $(date +%H:%M:%S)"
  ) &
done
wait
echo "== all done $(date +%H:%M:%S)"
