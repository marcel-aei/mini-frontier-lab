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
    PYTHONPATH=/opt/lab/src "$HOME/.local/bin/uv" run -q --no-project --with boto3 --with numpy python \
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
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh  # the version of the runs of chapters 10 and 11
export PATH="$HOME/.local/bin:$PATH"
uv venv -q -p 3.12 --managed-python .gpu  # with headers: Triton compiles against Python.h
. .gpu/bin/activate
if [ "${PLAN#ie-}" != "$PLAN" ] || [ "${PLAN#si-}" != "$PLAN" ]; then  # chapters 14 and 16: the production engine pins its own torch
  uv pip install -q -r scripts/gpu/vllm-requirements.txt || { echo "== engine not installed"; exit 1; }
  uv pip install -q --no-deps -e .
  export VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_XET=1
else
uv pip install -q "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132 || echo "== torch install failed"
PIN=""  # the post-training and hardware plans install the versions chapter 10's runs used
QWEN=""  # plans that load the customer's model (chapter 10's pt-*, chapter 12's hw-*, 13's sv-*)
if [ "${PLAN#pt-}" != "$PLAN" ] || [ "${PLAN#hw-}" != "$PLAN" ] || [ "${PLAN#sv-}" != "$PLAN" ]; then
  PIN="-c scripts/gpu/posttrain-constraints.txt"; QWEN=1
fi
uv pip install -q $PIN numpy regex rustbpe tiktoken pyarrow matplotlib httpx python-dotenv transformers boto3
uv pip install -q --no-deps -e .
if [ -n "$QWEN" ]; then  # Qwen3.5's linear attention and flash attention: Triton and Hub kernels
  # without them the run is not the recorded one (reference kernels, SDPA out of memory): stop
  uv pip install -q $PIN flash-linear-attention kernels || { echo "== kernels not installed"; exit 1; }
fi
fi
nvidia-smi -L || echo "no GPU (plan $PLAN)"

DATA=/data; OUT=/out; mkdir -p $DATA $OUT
if [ "$PLAN" != "prep" ] && [ -z "${QWEN-1}" ] && [ -n "$BUCKET" ]; then  # pt-*, hw-*, sv-*, ie-*, si-*: no shards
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
  hw-bench) python scripts/hardware_gpu.py "$PLAN" $COMMON $ARGS ;;
  ie-bench) python scripts/inference_gpu.py "$PLAN" $COMMON $ARGS ;;
  si-*) python scripts/improve_gpu.py "$PLAN" $COMMON $ARGS ;;
  sv-bench) python scripts/serving_gpu.py "$PLAN" $COMMON $ARGS ;;
  hw-multi) OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node "$GPUS" scripts/hardware_gpu.py "$PLAN" $COMMON $ARGS ;;
  prep)  python scripts/pretrain_gpu.py prep --data $DATA ${BUCKET:+--remote $BUCKET/data} $ARGS ;;
  main)  OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node "$GPUS" scripts/pretrain_gpu.py main $COMMON $ARGS ;;
  *)     python scripts/pretrain_gpu.py "$PLAN" $COMMON $ARGS ;;
esac
echo "== exit $?"
