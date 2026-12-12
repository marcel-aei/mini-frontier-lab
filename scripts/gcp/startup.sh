#!/bin/bash
# Startup script of a training VM (scripts/gcp/launch.py). Installs the GPU build of PyTorch,
# checks out the commit that started the run, runs the plan, copies the results to the bucket
# and deletes the VM. Whatever happens, the VM is deleted at its --max-run-duration.
set -uo pipefail
md() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/$1"; }
PLAN=$(md attributes/plan); RUN=$(md attributes/run-id); REPO=$(md attributes/repo)
COMMIT=$(md attributes/commit); BUCKET=$(md attributes/bucket); MAXSEC=$(md attributes/max-seconds)
ARGS=$(md attributes/args || true); NAME=$(md name); ZONE=$(md zone | awk -F/ '{print $NF}')
LOG=/var/log/lab-run.log
exec > >(tee -a "$LOG") 2>&1

finish() {
  echo "== finishing $RUN"
  [ -n "$BUCKET" ] && gcloud storage cp "$LOG" "$BUCKET/runs/$RUN/vm.log" || true
  gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet
}
trap finish EXIT

echo "== $RUN: plan $PLAN at $COMMIT, at most $MAXSEC s of training"
export HOME=/root
cd /opt
git clone -q "https://github.com/$REPO" lab && cd lab && git checkout -q "$COMMIT"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -q -p 3.12 .gpu
. .gpu/bin/activate
uv pip install -q "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132
uv pip install -q numpy regex rustbpe tiktoken pyarrow matplotlib httpx python-dotenv transformers
uv pip install -q --no-deps -e .
nvidia-smi -L || echo "no GPU (plan $PLAN)"

DATA=/data; OUT=/out; mkdir -p $DATA $OUT
if [ "$PLAN" != "prep" ] && [ "${PLAN#pt-}" = "$PLAN" ] && [ -n "$BUCKET" ]; then
  gcloud storage cp -r "$BUCKET/data/*" $DATA/
fi
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
COMMON="--data $DATA --out $OUT --max-seconds $MAXSEC"
[ -n "$BUCKET" ] && COMMON="$COMMON --remote $BUCKET/runs/$RUN"
case "$PLAN" in
  pt-*)  python scripts/posttrain_gpu.py "$PLAN" $COMMON $ARGS ;;
  prep)  python scripts/pretrain_gpu.py prep --data $DATA ${BUCKET:+--remote $BUCKET/data} $ARGS ;;
  main)  OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node "$GPUS" scripts/pretrain_gpu.py main $COMMON $ARGS ;;
  *)     python scripts/pretrain_gpu.py "$PLAN" $COMMON $ARGS ;;
esac
echo "== exit $?"
