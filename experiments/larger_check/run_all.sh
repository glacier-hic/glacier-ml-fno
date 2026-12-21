#!/usr/bin/env bash
# Larger check: train, then score on the test set and the validation events, run by run.
#
#   DATA=~/prod/hydro/AuAu_0_10_v1 experiments/larger_check/run_all.sh            # all 8, GB10
#   DATA=~/prod/hydro/AuAu_0_10_v1 experiments/larger_check/run_all.sh M_s1 MP_s1 # selected
#   experiments/larger_check/run_all.sh B0_s1          # data from the OSDF (downloaded once)
#   N_EPOCHS=1 N_FILES=2 TAG=probe DATA=... experiments/larger_check/run_all.sh M_s1  # probe
#
# A run is <arm>_s<k>: arm B0, M, MP, MV, U, UG, UGT, UGN, U400, U400M48T, U400M64T, U800 or
# U800_30_40 (the yaml
# files here; an arm's own <arm>.eval_test.yaml replaces eval_test.yaml, e.g. another
# centrality's test set),
# seed s1=1234, s2=5678,
# s3=9012.  Environment:
#   DATA       a local copy with train/ and test/ (data_source local); unset = the OSDF,
#              osdf:///fno4hic/RHIC/hydro/AuAu_0_10_v1, downloaded into CACHE_DIR
#   RUNS_ROOT  where the runs go (default workflow_torch/runs/larger_check, git-ignored)
#   CACHE_DIR  the download cache (default data/cache of this clone)
#   N_EPOCHS, N_FILES (first N train files, first ceil(N/5) test files), TAG (suffix
#   _TAG to the run name): for probes; PYTHON (default python); ALLOW_CPU=1 trains without
#   a GPU (by default a run without one is refused, not run on the CPU)
#   UPLOAD     osdf:///fno4hic/... (or gs://...): after a run is DONE, upload its results to
#              UPLOAD/<run>/ (see upload() below); needs a login with write access
#              (glacier-osdf login).  A failed upload leaves the run DONE; calling the
#              script again with the same runs retries it.  UPLOAD_PREDICTIONS=0 leaves
#              eval_test/predictions.h5 (~3.8 GB) out.  GCS: GCS_KEY_FILE=<key.json>.
#
# Each run writes <RUNS_ROOT>/<run>[_TAG]/; TRAINED marks a finished training, DONE a
# finished run.  A run with DONE is skipped; one with TRAINED is only evaluated again; a
# started run without TRAINED is left alone (look at it: resume.py, or a new RUNS_ROOT).
# UPLOADED marks a finished upload.  A failed run is reported and the next one starts.  Needs the activated environment
# (AGENTS.md section 1) or the training image.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
PY=${PYTHON:-python}
runs_root=${RUNS_ROOT:-$repo/workflow_torch/runs/larger_check}
cache=${CACHE_DIR:-$repo/data/cache}
if [ -n "${DATA:-}" ]; then
  src=local; datadir=$(cd "$DATA" && pwd) || { echo "DATA=$DATA: no such directory"; exit 1; }
else
  src=osdf; datadir=osdf:///fno4hic/RHIC/hydro/AuAu_0_10_v1
fi
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=(B0_s1 M_s1 MP_s1 MV_s1 B0_s2 M_s2 MP_s2 MV_s2)
tag=${TAG:+_$TAG}
mkdir -p "$runs_root"
failed=()

if [ -n "${UPLOAD:-}" ]; then
  case $UPLOAD in
    osdf://*|pelican://*)
      tool=$("$PY" -c "from glacierfno.remote import _js_osdf; print(' '.join(_js_osdf()))") \
        || { echo "UPLOAD: no glacier-osdf / js_osdf.py found"; exit 1; }
      ns=/$(echo "${UPLOAD#*://}" | sed 's#^/*##' | cut -d/ -f1)
      # shellcheck disable=SC2086
      $tool status --namespace "$ns" \
        || echo "UPLOAD: no usable login for $ns yet: run '$tool login' before the first run ends";;
    gs://*) ;;
    *) echo "UPLOAD=$UPLOAD: osdf:///<namespace>/... or gs://..."; exit 1;;
  esac
fi

upload() {  # the results of a DONE run -> $UPLOAD/<run>/, through glacierfno.remote.upload_dir
  # what: the configs, provenance and logs; out/; eval_test/ and eval_val/; from checkpoints/
  # the best model (weights + metadata), last_model.pt (weights, optimizer, scheduler: to
  # continue training), normalizer.npz, config.yaml, data_manifest.json, embedding_grid.json.
  # Left out: optimizer.pt/scheduler.pt of the best save, checkpoint_20/40 (crash recovery).
  # Staged as hard links in <run>/.upload_stage (no copy), removed afterwards.
  local st="$rd/.upload_stage" f
  rm -rf "$st"; mkdir -p "$st/checkpoints"
  for f in "$rd"/*.yaml "$rd"/*.stdout "$rd"/train.time "$rd"/train.stderr "$rd"/provenance.txt \
           "$rd"/TRAINED "$rd"/DONE; do [ -f "$f" ] && ln "$f" "$st/"; done
  for f in best_model_state_dict.pt best_model_metadata.pkl manifest.pt last_model.pt \
           normalizer.npz config.yaml data_manifest.json embedding_grid.json; do
    [ -f "$rd/checkpoints/$f" ] && ln "$rd/checkpoints/$f" "$st/checkpoints/"
  done
  for d in out eval_test eval_val; do [ -d "$rd/$d" ] && cp -al "$rd/$d" "$st/$d"; done
  [ "${UPLOAD_PREDICTIONS:-1}" = 0 ] && rm -f "$st/eval_test/predictions.h5"
  echo "[$name] uploading $(du -shL "$st" | cut -f1) to $UPLOAD/$name/ ($(date '+%m-%d %H:%M'))"
  if "$PY" - "$st" "$UPLOAD/$name" "${GCS_KEY_FILE:-}" > "$rd/upload.log" 2>&1 <<'EOF'
import sys
from glacierfno.remote import upload_dir
upload_dir(sys.argv[1], sys.argv[2], gcs_key_file=sys.argv[3] or None)
EOF
  then date -Is > "$rd/UPLOADED"; echo "[$name] uploaded"
  else echo "[$name] upload FAILED: $rd/upload.log (call again to retry)"; failed+=("$name:upload")
  fi
  rm -rf "$st"
}

fill() {  # template -> run file: placeholders, then the probe cuts
  sed -e "s#RUNDIR#$rd#g" -e "s#DATA_SOURCE#$src#g" -e "s#DATADIR#$datadir#g" \
      -e "s#CACHEDIR#$cache#g" -e "s#^seed: SEED#seed: $seed#" "$1" > "$2"
  if [ -n "${N_FILES:-}" ]; then
    "$PY" - "$2" "$N_FILES" <<'EOF'
import re, sys
p, n = sys.argv[1], int(sys.argv[2])
nt = -(-n // 5)
out, kept = [], {'train': 0, 'test': 0}
for line in open(p):
    m = re.match(r'\s+- (?:train2?/)?AuAu_\d+_\d+_v1_(train2?|test)_\d+\.h5', line)  # train/, train2/: one count
    if m:
        kind = 'test' if m.group(1) == 'test' else 'train'
        kept[kind] += 1
        if kept[kind] > (n if kind == 'train' else nt):
            continue
    out.append(line)
open(p, 'w').writelines(out)
EOF
  fi
}

for r in "${runs[@]}"; do
  arm=${r%_s*}; k=${r##*_s}
  case $k in 1) seed=1234;; 2) seed=5678;; 3) seed=9012;; *) echo "[$r] unknown seed index"; failed+=("$r"); continue;; esac
  if [ ! -f "$here/$arm.yaml" ] || [ "$arm" = "$r" ]; then echo "[$r] no arm $arm"; failed+=("$r"); continue; fi
  if [ "$src" = osdf ] && { ! grep -q "AuAu_0_10_v1" "$here/$arm.yaml" || grep -q "AuAu_30_40_v1" "$here/$arm.yaml"; }; then  # the OSDF default is 0-10 % only
    echo "[$r] arm $arm is not AuAu_0_10_v1: set DATA to its data"; failed+=("$r"); continue; fi
  name="$r$tag"; rd="$runs_root/$name"
  if [ -f "$rd/DONE" ]; then
    echo "[$name] done, skipped"
    [ -n "${UPLOAD:-}" ] && [ ! -f "$rd/UPLOADED" ] && upload
    continue
  fi
  if [ -e "$rd/train.stdout" ] && [ ! -f "$rd/TRAINED" ]; then
    echo "[$name] started before but not finished: left alone"; failed+=("$name"); continue
  fi
  mkdir -p "$rd"
  if [ ! -f "$rd/TRAINED" ]; then
    fill "$here/$arm.yaml" "$rd/train.yaml"
    [ -n "${N_EPOCHS:-}" ] && sed -i "s#^n_epochs: .*#n_epochs: $N_EPOCHS#" "$rd/train.yaml"
    {
      echo "run: $name   started: $(date -Is)   host: $(hostname)   data: $datadir ($src)"
      commit=$(git -C "$repo" rev-parse HEAD 2>/dev/null || cat "$repo/.git_commit" 2>/dev/null || echo n/a)
      echo "git: $commit  branch: $(git -C "$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo n/a)"
      git -C "$repo" status --short 2>/dev/null || true
      "$PY" -c "import torch, neuralop, glacierfno; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'neuralop', neuralop.__file__, 'glacierfno', glacierfno.__version__, glacierfno.__file__)"
      nvidia-smi -L 2>/dev/null || true
      cat /opt/glacier-ml-fno/BUILD_INFO.txt 2>/dev/null || true
    } > "$rd/provenance.txt"
    # train.py falls back to the CPU without a GPU, silently and ~50x slower (it happened
    # on the GH200 when the containers lost GPU access mid-run): refuse instead
    if [ "${ALLOW_CPU:-0}" != 1 ] && ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() or torch.backends.mps.is_available() else 1)"; then
      echo "[$name] NO GPU visible (torch.cuda.is_available() is False): not training (ALLOW_CPU=1 to override)"
      failed+=("$name"); continue
    fi
    echo "[$name] training ($(date '+%m-%d %H:%M'))"
    cd "$repo/workflow_torch"
    if [ -x /usr/bin/time ]; then
      /usr/bin/time -v "$PY" train.py --config "$rd/train.yaml" > "$rd/train.stdout" 2> "$rd/train.time"
    else
      t0=$(date +%s)
      "$PY" train.py --config "$rd/train.yaml" > "$rd/train.stdout" 2> "$rd/train.stderr"
      st=$?; echo "Elapsed (wall clock) time (h:mm:ss or m:ss): 0:$(( $(date +%s) - t0 ))" > "$rd/train.time"; (exit $st)
    fi
    st=$?
    if [ $st -ne 0 ]; then echo "[$name] training FAILED (exit $st): $rd/train.time"; failed+=("$name"); continue; fi
    date -Is > "$rd/TRAINED"
  fi
  cd "$repo/workflow_torch"
  ok=1
  for e in test val; do
    ev="$here/eval_$e.yaml"; [ -f "$here/$arm.eval_$e.yaml" ] && ev="$here/$arm.eval_$e.yaml"
    fill "$ev" "$rd/eval_$e.yaml"
    echo "[$name] evaluating on $e ($(date '+%m-%d %H:%M'))"
    "$PY" evaluate.py --config "$rd/eval_$e.yaml" > "$rd/eval_$e.stdout" 2>&1 \
      || { echo "[$name] evaluation on $e FAILED: $rd/eval_$e.stdout"; ok=0; }
  done
  if [ $ok -eq 1 ]; then
    date -Is > "$rd/DONE"; echo "[$name] done ($(date '+%m-%d %H:%M'))"
    [ -n "${UPLOAD:-}" ] && upload
  else failed+=("$name"); fi
done
RUNS_ROOT="$runs_root" "$PY" "$here/summarize.py" --tag "${TAG:-}"
if [ -n "${UPLOAD:-}" ] && [ -z "${TAG:-}" ]; then
  # the experiment's README and the summary tables next to the runs: UPLOAD/README.md, ...
  st="$runs_root/.upload_top"; rm -rf "$st"; mkdir -p "$st"
  cp "$here/README.md" "$here"/results/summary.json "$here"/results/summary.md "$st/" 2>/dev/null
  "$PY" -c "import sys; from glacierfno.remote import upload_dir; upload_dir(sys.argv[1], sys.argv[2], gcs_key_file=sys.argv[3] or None)" \
    "$st" "$UPLOAD" "${GCS_KEY_FILE:-}" > "$runs_root/upload_top.log" 2>&1 \
    && echo "README and summary -> $UPLOAD/" \
    || echo "upload of README and summary FAILED: $runs_root/upload_top.log"
  rm -rf "$st"
fi
[ ${#failed[@]} -eq 0 ] || { echo "not finished: ${failed[*]}"; exit 1; }
