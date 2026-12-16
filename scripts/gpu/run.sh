# Body of the startup script of every GPU machine, on every provider (lab.core.compute).
# scripts/gpu/ctl.py puts a header in front of it that sets PLAN, RUN, REPO, COMMIT, BUCKET,
# MAXSEC, ARGS, NAME and DEADLINE, the store's variables where the provider needs them, and the
# shell function self_terminate. The body checks out the commit that started the run, installs
# the GPU build of PyTorch, fetches the data from the store, runs the plan, copies the results
# back and deletes the machine; at DEADLINE it deletes the machine whatever is still running.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # long contexts of varying length
LOG=/var/log/lab-run.log
exec > >(tee -a "$LOG" /dev/console) 2>&1  # the console shows it in the provider's serial log


finish() {
  echo "== finishing $RUN"
  if [ -n "$BUCKET" ]; then  # works also when the run failed before its environment existed
    PYTHONPATH=/opt/lab/src "$HOME/.local/bin/uv" run -q --no-project --with boto3 python \
      -m lab.core.store up "$LOG" "$BUCKET/runs/$RUN/vm.log" \
      || /opt/lab/.gpu/bin/python -m lab.core.store up "$LOG" "$BUCKET/runs/$RUN/vm.log"
  fi
  self_terminate
}
trap finish EXIT
# at the deadline: keep the log (results that the plan uploads as it goes are already there)
( sleep $(( DEADLINE - $(date +%s) )); echo "== deadline reached"; finish ) &

echo "== $RUN: plan $PLAN at $COMMIT on $NAME, at most $MAXSEC s of training"
export HOME=/root
cd /opt
git clone -q "https://github.com/$REPO" lab && cd lab && git checkout -q "$COMMIT"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -q -p 3.12 --managed-python .gpu  # with headers: Triton compiles against Python.h
. .gpu/bin/activate
uv pip install -q "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132 || echo "== torch install failed"
uv pip install -q numpy regex rustbpe tiktoken pyarrow matplotlib httpx python-dotenv transformers boto3
uv pip install -q --no-deps -e .
if [ "${PLAN#pt-}" != "$PLAN" ]; then  # Qwen3.5's linear attention: Triton kernels instead of the slow reference
  uv pip install -q flash-linear-attention || echo "== flash-linear-attention not installed: reference kernels"
  uv pip install -q "kernels>=0.19.1,<0.20" || echo "== kernels not installed: SDPA attention"
fi
nvidia-smi -L || echo "no GPU (plan $PLAN)"

DATA=/data; OUT=/out; mkdir -p $DATA $OUT
if [ "$PLAN" != "prep" ] && [ "${PLAN#pt-}" = "$PLAN" ] && [ -n "$BUCKET" ]; then  # pt-*: no shards
  python -m lab.core.store down "$BUCKET/data" $DATA
fi
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
# setup and the download took part of the machine's lifetime: keep 15 minutes for the upload
LEFT=$(( DEADLINE - $(date +%s) - 900 ))
if [ "$LEFT" -lt "$MAXSEC" ]; then echo "== training limit cut from $MAXSEC to $LEFT s by the deadline"; MAXSEC=$LEFT; fi
COMMON="--data $DATA --out $OUT --max-seconds $MAXSEC"
[ -n "$BUCKET" ] && COMMON="$COMMON --remote $BUCKET/runs/$RUN"
case "$PLAN" in
  pt-*)  python scripts/posttrain_gpu.py "$PLAN" $COMMON $ARGS ;;
  prep)  python scripts/pretrain_gpu.py prep --data $DATA ${BUCKET:+--remote $BUCKET/data} $ARGS ;;
  main)  OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node "$GPUS" scripts/pretrain_gpu.py main $COMMON $ARGS ;;
  *)     python scripts/pretrain_gpu.py "$PLAN" $COMMON $ARGS ;;
esac
echo "== exit $?"
