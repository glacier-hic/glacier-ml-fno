#!/usr/bin/env bash
# The larger check on a Lambda (or any docker + NVIDIA) instance, in the training image.
# Run on the instance, from a directory with space for the data (30 GB) and the runs
# (~15 GB each):
#
#   git clone https://github.com/glacier-hic/glacier-ml-fno.git   # main: the arms U, UG, UGT, UGN; code as glacier-v0.4.0
#   bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "M_s1 M_s2" "MP_s1 MP_s2"
#
# One argument per group: the runs in a group go one after another; the groups run in
# parallel, JOBS_PER_GPU (default 1) of them on each GPU: groups 0..J-1 on GPU 0, the next J
# on GPU 1, ...  Two jobs on one GPU (JOBS_PER_GPU=2) need the memory of both: on a GH200
# (96 GB) any two arms fit, MP (41 GB) + another (32 GB) peaked at 81.5 GB; never put two MP
# runs side by side.  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set, so a job's
# cache does not crowd out the other job.  Steps:
#   0. installs Lambda's guest agent (system metrics such as GPU and VRAM use, in the Lambda
#      console; https://docs.lambda.com/public-cloud/guest-agent/) unless GUEST_AGENT=0;
#      a failed install is reported and does not stop the script;
#   1. pulls IMAGE (default ghcr.io/glacier-hic/glacier-ml-fno:cu130-glacier-v0.4.0);
#   2. glacier-fno-check;
#   3. with UPLOAD (default osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check;
#      UPLOAD= turns it off): the OSDF login.  Without a usable one, glacier-osdf login
#      prints a link and waits until someone opens it in a browser and logs in (an
#      account with write access to /fno4hic); it is kept in work/.config/js_osdf.  Then a
#      small upload as a check, UPLOAD/instances/<host>_<time>/instance.txt (nvidia-smi,
#      image, clone commit), which stays there; the script stops if it fails.
#      LOGIN_LATER=1 skips both: log in by hand before the first run ends;
#   4. downloads the train and test sets from the public OSDF once, into work/data/
#      (LOCAL_DATA=<dir with train/ and test/>: mounted read-only instead, no download);
#   5. runs each group's runs one after another, each in a FRESH container (run_all.sh
#      <run>), the clone mounted as /opt/glacier-ml-fno (this branch's code), runs in
#      work/runs/, logs in work/gpu<i>.log, nvidia-smi every 30 s in work/gpu.csv.  Each
#      finished run is uploaded to UPLOAD/<run>/ (run_all.sh).
#      One container per run, with the GPU's device files passed explicitly (--device):
#      a container that runs for hours can lose the GPU when the host's systemd reloads
#      (the device permissions of running containers are reset; torch then sees no
#      CUDA).  That happened on a GH200 after ~5 h, and train.py fell back to the CPU;
#      run_all.sh now refuses to train without a GPU, so a lost GPU fails loudly.
#   N_EPOCHS, N_FILES, TAG are passed to run_all.sh (probes).
#   MIXED=1 (the arms MX400, MX400E): step 4 downloads AuAu_0_10_v1 (train, train2, test) and
#   AuAu_30_40_v1 (train, test) into work/data/<production>/, and DATA is work/data, their
#   parent; LOCAL_DATA is then that parent.  Set UPLOAD to the runs' OSDF folder, e.g.
#   osdf:///fno4hic/RHIC/models/AuAu_mixed_v1/larger_check.
# work/runs/ keeps everything, also what is not uploaded (checkpoint_20/40): copy back
# what you want before the instance goes (rsync -a ubuntu@HOST:work/runs/ ...).
set -euo pipefail
[ $# -ge 1 ] || { sed -n 2,44p "$0"; exit 1; }
clone=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${IMAGE:-ghcr.io/glacier-hic/glacier-ml-fno:cu130-glacier-v0.4.0}
work=$(pwd)/work
mkdir -p "$work/data" "$work/runs"
if [ -n "${LOCAL_DATA:-}" ]; then
  LOCAL_DATA=$(cd "$LOCAL_DATA" && pwd)
  DATA_MOUNT=(-v "$LOCAL_DATA:/data:ro"); DATA_IN=/data
else
  DATA_MOUNT=(); DATA_IN=/work/data/AuAu_0_10_v1
  [ "${MIXED:-0}" = 1 ] && DATA_IN=/work/data      # the parent of both productions
fi
SUDO=; docker info >/dev/null 2>&1 || SUDO=sudo
DR="$SUDO docker run --rm --gpus all --ipc=host --user $(id -u):$(id -g) -e HOME=/work -e PYTHONUNBUFFERED=1
    -v $clone:/opt/glacier-ml-fno -v $work:/work"

UPLOAD=${UPLOAD-osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check}

if [ "${GUEST_AGENT:-1}" != 0 ]; then
  if systemctl is-active --quiet lambda-guest-agent 2>/dev/null; then
    echo "guest agent: already running"
  elif curl -fsSL https://lambdalabs-guest-agent.s3.us-west-2.amazonaws.com/scripts/install.sh | sudo bash \
       > "$work/guest_agent_install.log" 2>&1 && systemctl is-active --quiet lambda-guest-agent; then
    echo "guest agent: installed and running (metrics in the Lambda console)"
  else
    echo "guest agent: install FAILED ($work/guest_agent_install.log); going on without it"
  fi
fi
$SUDO docker pull -q "$IMG"
$DR "$IMG" glacier-fno-check
if [ -n "$UPLOAD" ] && [ -n "${LOGIN_LATER:-}" ]; then
  # start training now, log in before the first run ends (its upload needs the login):
  #   sudo docker run --rm --user $(id -u):$(id -g) -e HOME=/work -v $PWD/work:/work IMAGE glacier-osdf login
  echo "LOGIN_LATER: no login or upload check now; log in before the first run is DONE"
elif [ -n "$UPLOAD" ]; then
  ns=/$(echo "${UPLOAD#*://}" | sed 's#^/*##' | cut -d/ -f1)
  if ! $DR "$IMG" glacier-osdf status --namespace "$ns"; then
    echo "OSDF login for $ns: open the link below in a browser and log in ($(date +%H:%M))"
    $DR "$IMG" glacier-osdf login --namespace "$ns"
  fi
  chk="$work/upload_check/instance"; mkdir -p "$chk"
  { echo "host $(hostname)  $(date -Is)  image $IMG"
    $SUDO docker image inspect --format '{{index .RepoDigests 0}}' "$IMG" 2>/dev/null || true
    echo "clone $(git -C "$clone" rev-parse HEAD 2>/dev/null) ($(git -C "$clone" rev-parse --abbrev-ref HEAD 2>/dev/null))"
    nvidia-smi; } > "$chk/instance.txt"
  dest="$UPLOAD/instances/$(hostname)_$(date +%Y%m%d-%H%M)"
  $DR "$IMG" python -c "import sys; from glacierfno.remote import upload_dir; upload_dir(sys.argv[1], sys.argv[2])" \
    /work/upload_check/instance "$dest" \
    || { echo "upload check to $dest FAILED: no training started"; exit 1; }
  echo "upload check ok: $dest/instance.txt"
fi
if [ "${MIXED:-0}" = 1 ]; then
  sets="AuAu_0_10_v1/train AuAu_0_10_v1/train2 AuAu_0_10_v1/test AuAu_30_40_v1/train AuAu_30_40_v1/test"
else
  sets=""; for s in train test ${EXTRA_DATA:-}; do sets="$sets AuAu_0_10_v1/$s"; done   # EXTRA_DATA=train2: U400/U800
fi
for ps in $sets; do
  [ -n "${LOCAL_DATA:-}" ] && break
  prod=${ps%/*}; s=${ps#*/}
  n=$(ls "$work/data/$ps"/*.h5 2>/dev/null | wc -l || true)   # none yet: ls fails (pipefail)
  case $ps in */train2) want=128;; AuAu_30_40_v1/train) want=168;; */train) want=40;; */test) want=8;; *) want=1;; esac
  if [ "$n" -lt "$want" ]; then
    echo "downloading $ps ($(date +%H:%M))"
    $DR "$IMG" glacier-osdf download "RHIC/hydro/$ps" --what pair --to "/work/data/$prod"
  fi
done
if [ "${MIXED:-0}" = 1 ]; then
  ls "${LOCAL_DATA:-$work/data}"/AuAu_*_v1/train*/*.h5 "${LOCAL_DATA:-$work/data}"/AuAu_*_v1/test/*.h5 | wc -l
else
  ls "${LOCAL_DATA:-$work/data/AuAu_0_10_v1}"/train*/*.h5 "${LOCAL_DATA:-$work/data/AuAu_0_10_v1}"/test/*.h5 | wc -l
fi

nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
  --format=csv -l 30 > "$work/gpu.csv" 2>&1 &
smi=$!
gpu_devices() {  # --device flags for GPU index $1: its /dev/nvidiaN and the control devices
  local minor f
  minor=$(nvidia-smi -q -i "$1" 2>/dev/null | awk -F: '/Minor Number/ {gsub(/ /, "", $2); print $2; exit}')
  [ -n "$minor" ] && [ -e "/dev/nvidia$minor" ] && printf -- '--device=/dev/nvidia%s ' "$minor"
  for f in nvidiactl nvidia-uvm nvidia-uvm-tools nvidia-modeset; do
    [ -e "/dev/$f" ] && printf -- '--device=/dev/%s ' "$f"
  done
  return 0
}

run_group() {  # $1 = GPU index, then the group's runs: one fresh container per run
  local gpu=$1 r st=0 devs
  shift
  devs=$(gpu_devices "$gpu")
  for r in "$@"; do
    echo "[$r] fresh container on GPU $gpu ($(date '+%m-%d %H:%M'))"
    # shellcheck disable=SC2086
    $SUDO docker run --rm --gpus "device=$gpu" $devs --ipc=host --user "$(id -u):$(id -g)" \
      -e HOME=/work -e PYTHONUNBUFFERED=1 \
      -v "$clone:/opt/glacier-ml-fno" -v "$work:/work" "${DATA_MOUNT[@]}" \
      -e DATA="$DATA_IN" -e RUNS_ROOT=/work/runs -e CACHE_DIR=/work/cache \
      -e PYTHON=python -e UPLOAD="$UPLOAD" \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e N_EPOCHS -e N_FILES -e TAG \
      "$IMG" bash /opt/glacier-ml-fno/experiments/larger_check/run_all.sh "$r" || st=1
  done
  return $st
}

pids=(); i=0
for group in "$@"; do
  gpu=$((i / ${JOBS_PER_GPU:-1}))
  # shellcheck disable=SC2086
  run_group "$gpu" $group > "$work/gpu$i.log" 2>&1 &
  pids+=($!); echo "group $i on GPU $gpu: $group (log work/gpu$i.log)"; i=$((i + 1))
done
st=0; for p in "${pids[@]}"; do wait "$p" || st=1; done
kill $smi 2>/dev/null || true
$DR -e RUNS_ROOT=/work/runs -e TAG "$IMG" python \
  /opt/glacier-ml-fno/experiments/larger_check/summarize.py --tag "${TAG:-}" || true
echo "all GPUs finished ($(date)), exit $st"
exit $st
