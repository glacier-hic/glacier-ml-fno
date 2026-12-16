#!/usr/bin/env bash
# The larger check on a Lambda (or any docker + NVIDIA) instance, in the training image.
# Run on the instance, from a directory with space for the data (30 GB) and the runs
# (~15 GB each):
#
#   git clone -b larger-check https://github.com/glacier-hic/glacier-ml-fno.git
#   bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "M_s1 M_s2" "MP_s1 MP_s2"
#
# One argument per GPU: the runs in it go one after another on that GPU (GPU 0 the first
# argument, GPU 1 the second, ...); the GPUs run in parallel.  Steps:
#   1. pulls IMAGE (default ghcr.io/glacier-hic/glacier-ml-fno:cu130-glacier-v0.2.0);
#   2. glacier-fno-check;
#   3. downloads the train and test sets from the public OSDF once, into work/data/;
#   4. starts run_all.sh per GPU, the clone mounted as /opt/glacier-ml-fno (this branch's
#      code), runs in work/runs/, logs in work/gpu<i>.log, nvidia-smi every 30 s in
#      work/gpu.csv.
# Copy work/runs/ back afterwards (rsync -a ubuntu@HOST:work/runs/ ...).
set -euo pipefail
[ $# -ge 1 ] || { sed -n 2,18p "$0"; exit 1; }
clone=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${IMAGE:-ghcr.io/glacier-hic/glacier-ml-fno:cu130-glacier-v0.2.0}
work=$(pwd)/work
mkdir -p "$work/data" "$work/runs"
SUDO=; docker info >/dev/null 2>&1 || SUDO=sudo
DR="$SUDO docker run --rm --gpus all --ipc=host --user $(id -u):$(id -g) -e HOME=/work
    -v $clone:/opt/glacier-ml-fno -v $work:/work"

$SUDO docker pull -q "$IMG"
$DR "$IMG" glacier-fno-check
for s in train test; do
  n=$(ls "$work/data/AuAu_0_10_v1/$s"/*.h5 2>/dev/null | wc -l)
  want=$([ $s = train ] && echo 40 || echo 8)
  if [ "$n" -lt "$want" ]; then
    echo "downloading $s ($(date +%H:%M))"
    $DR "$IMG" glacier-osdf download "RHIC/hydro/AuAu_0_10_v1/$s" --what pair --to /work/data/AuAu_0_10_v1
  fi
done
ls "$work/data/AuAu_0_10_v1"/{train,test}/*.h5 | wc -l

nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
  --format=csv -l 30 > "$work/gpu.csv" 2>&1 &
smi=$!
pids=(); i=0
for group in "$@"; do
  # shellcheck disable=SC2086
  $SUDO docker run --rm --gpus "device=$i" --ipc=host --user "$(id -u):$(id -g)" -e HOME=/work \
    -v "$clone:/opt/glacier-ml-fno" -v "$work:/work" \
    -e DATA=/work/data/AuAu_0_10_v1 -e RUNS_ROOT=/work/runs -e CACHE_DIR=/work/cache \
    -e PYTHON=/opt/venv/bin/python \
    "$IMG" bash /opt/glacier-ml-fno/experiments/larger_check/run_all.sh $group \
    > "$work/gpu$i.log" 2>&1 &
  pids+=($!); echo "GPU $i: $group (log work/gpu$i.log)"; i=$((i + 1))
done
st=0; for p in "${pids[@]}"; do wait "$p" || st=1; done
kill $smi 2>/dev/null || true
$DR -e RUNS_ROOT=/work/runs "$IMG" /opt/venv/bin/python \
  /opt/glacier-ml-fno/experiments/larger_check/summarize.py || true
echo "all GPUs finished ($(date)), exit $st"
exit $st
