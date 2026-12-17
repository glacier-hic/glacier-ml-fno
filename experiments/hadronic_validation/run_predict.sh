#!/bin/bash
# Hadronic validation, step 1: the FNO predictions of the test events, one prediction file per
# test file and run (workflow_torch/predict.py: physical units, the production layout).
# Existing outputs are skipped, so the script can be rerun to fill gaps.
#
#   bash experiments/hadronic_validation/run_predict.sh            # defaults below
#   RUNS="B0_s2 MV_s2" CHECKPOINT=last bash experiments/hadronic_validation/run_predict.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RUNS_ROOT=${RUNS_ROOT:-$REPO/workflow_torch/runs/larger_check}   # the trained runs
RUNS=${RUNS:-"B0_s2 MV_s2 MV_s1"}
CHECKPOINT=${CHECKPOINT:-best}
TEST_DIR=${TEST_DIR:-$HOME/prod/hydro/AuAu_0_10_v1/test}          # MUSIC's test files
OUT=${OUT:-$HOME/Glacier/hadronic_validation/predictions}
PYTHON=${PYTHON:-python}
export PYTHONPATH=$REPO/python:$REPO/external/neuraloperator-4d-2.0.0${PYTHONPATH:+:$PYTHONPATH}

cd "$REPO/workflow_torch"
for run in $RUNS; do
  files=()
  for f in "$TEST_DIR"/*.h5; do
    [ -e "$OUT/$(basename "$f" .h5)_${run}_${CHECKPOINT}.h5" ] || files+=("$f")
  done
  [ ${#files[@]} -eq 0 ] && { echo "== $run: all predicted"; continue; }
  echo "== $run: ${#files[@]} files  $(date +%H:%M:%S)"
  "$PYTHON" predict.py --run "$RUNS_ROOT/$run" --checkpoint "$CHECKPOINT" --out-dir "$OUT" \
      "${files[@]}" || exit 1
done
echo "== predictions done $(date +%H:%M:%S)"
