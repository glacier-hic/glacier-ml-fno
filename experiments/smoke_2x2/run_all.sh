#!/usr/bin/env bash
# vz / tau-wrap smoke test: train, evaluate and diagnose each run in turn.
#
#   experiments/smoke_2x2/run_all.sh                 # B0 P1 C0 C1 B0s2
#   experiments/smoke_2x2/run_all.sh C0 C1           # selected runs
#   N_EPOCHS=1 TAG=timing experiments/smoke_2x2/run_all.sh B0 C0   # timing probe
#
# Outputs go to workflow_torch/runs/smoke_2x2/<run>[_TAG]/ (git-ignored); a run with
# a DONE marker is skipped.  Needs the activated environment (AGENTS.md section 1).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
cd "$repo/workflow_torch"
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=(B0 P1 C0 C1 B0s2)
tag=${TAG:+_$TAG}

for r in "${runs[@]}"; do
  name="$r$tag"; rd="runs/smoke_2x2/$name"
  if [ -f "$rd/DONE" ]; then echo "[$name] done, skipped"; continue; fi
  mkdir -p "$rd"
  cfg="$rd/train.yaml"
  sed -e "s#/smoke_2x2/$r/#/smoke_2x2/$name/#g" "$here/$r.yaml" > "$cfg"
  [ -n "${N_EPOCHS:-}" ] && sed -i "s#^n_epochs: .*#n_epochs: $N_EPOCHS#" "$cfg"
  {
    echo "run: $name   started: $(date -Is)   host: $(hostname)"
    # a clone has git; a copy made with `git archive` carries the commit in .git_commit
    commit=$(git -C "$repo" rev-parse HEAD 2>/dev/null || cat "$repo/.git_commit" 2>/dev/null || echo n/a)
    echo "git: $commit  branch: $(git -C "$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo n/a)"
    git -C "$repo" status --short 2>/dev/null || true
    python -c "import torch, neuralop, glacierfno; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'neuralop', neuralop.__file__, 'glacierfno', glacierfno.__file__)"
    nvidia-smi -L 2>/dev/null || true
    cat /opt/glacier-ml-fno/BUILD_INFO.txt 2>/dev/null || true
  } > "$rd/provenance.txt"
  echo "[$name] training ($(date +%H:%M))"
  t0=$(date +%s)
  if [ -x /usr/bin/time ]; then
    /usr/bin/time -v python train.py --config "$cfg" > "$rd/train.stdout" 2> "$rd/train.time"
  else
    python train.py --config "$cfg" > "$rd/train.stdout" 2> "$rd/train.stderr"
    echo "Elapsed (wall clock) time (h:mm:ss or m:ss): 0:$(( $(date +%s) - t0 ))" > "$rd/train.time"
  fi
  sed -e "s#RUNDIR#./$rd#g" "$here/eval.yaml" > "$rd/eval.yaml"
  echo "[$name] evaluating ($(date +%H:%M))"
  python evaluate.py --config "$rd/eval.yaml" > "$rd/eval.stdout" 2>&1
  date -Is > "$rd/DONE"
  echo "[$name] done ($(date +%H:%M))"
done
# every finished run with this tag, not only this batch: the table grows run by run
python "$here/summarize.py" --tag "${TAG:-}"
