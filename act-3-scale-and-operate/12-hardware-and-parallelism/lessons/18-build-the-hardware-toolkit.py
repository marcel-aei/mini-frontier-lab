"""12.18 · Build session: the hardware toolkit.

The branch ``stage/12-hardware-and-parallelism`` builds ``lab.hardware`` in six commits. Check it
out with ``make stage CHAPTER=12``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the recorded fp8 runs and GPU measurements in
   ``data/fixtures/12``. Red tests.
2. The datasheet and the roofline: accelerators with their prices, the bound of a kernel and of a
   decode step of the customer's model, the largest batch that fits, the floor of a token's cost,
   and what one retraining of chapter 10 costs per week.
3. Kernels: the timed copies and matrix products, the fused normalization in Triton, the online
   softmax and tiled attention, and the bytes each attention moves.
4. Precision and memory: fp8 with and without a scale per tensor, and the planner that counts
   what a training step keeps (weights, gradients, optimizer states, activations, casts), for
   full training, LoRA and the ZeRO stages.
5. Many GPUs: the ring's reduce-scatter and all-gather, data parallelism with buckets and
   overlap, a sharded model as in ZeRO-3, a tensor-parallel MLP and the pipeline's bubble, each
   checked against one process.
6. Operating a run: the checkpoint interval and the choice between preemptible and on demand, the
   monitor's alarm rules and the MFU, the GPU plans and the readout. The checkpoint is green.

This script is the acceptance run at the end: every model of the chapter against the recording
it predicts.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/lessons/18-build-the-hardware-toolkit.py

Everything runs on a CPU from the recordings. The fp8 runs are trained again with
``uv run python scripts/train_chapter12.py``; the GPU measurements need the workflow
*Train on GPU* with the plans ``hw-bench`` and ``hw-multi`` (`docs/gpu-providers.md`).

Exercise: ``memory.gpt_step`` counts the activations a training step keeps. Predict, before
running anything, how the planner's activations change if a block's attention kept its scores
(a naive attention instead of the fused one) at a context of 2,048, and why goal 2 of the
checkpoint would then fail at this context but pass at 64; then change ``sdpa`` in the
checkpoint's config and run it. The reference is the docstring of ``gpt_activation_bytes``;
read it after your prediction.
"""

from __future__ import annotations

import json

import torch

from lab.hardware import budget, collectives, flash, monitor, roofline, specs, spot
from lab.hardware import examples as X
from lab.pretrain import examples as PX

H100 = specs.ACCELERATORS["H100 80GB"]


def show_roofline() -> None:
    print("Step 2: the datasheet, the roofline and one retraining\n")
    r = budget.retraining()
    print(
        f"  retraining of chapter 10: {r.seconds / 3600:.2f} hours, {r.usd:.2f} USD, sampling {r.sampling_share:.0%} of GRPO"
    )
    m = X.gpu("roofline")
    copy = max(x["bytes_per_s"] for x in m["copy"])
    best = max(x["flops_per_s"] for x in m["matmul"] if x["m"] == x["n"] == x["k"])
    print(
        f"  measured on an H100: copy {copy / H100.bandwidth:.0%} of the datasheet, bf16 {best / H100.flops['bf16']:.0%}"
    )
    qwen = roofline.qwen35_2b()
    for row in X.gpu("decode")["rows"]:
        if row["path"] == "forward" and row["context"] == 2048 and row["batch"] in (1, 256):
            b = roofline.decode_step(H100, qwen, row["batch"], 2048)
            print(
                f"  decode at batch {row['batch']:3d}: {row['seconds'] * 1e3:.1f} ms, bound {b.seconds * 1e3:.2f} ms ({b.bound}-bound)"
            )
    print()


def show_kernels() -> None:
    print("Step 3: tiled attention against the naive one\n")
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 256, 32, dtype=torch.float64) for _ in range(3))
    err = (flash.tiled_attention(q, k, v)[0] - flash.naive_attention(q, k, v)).abs().max().item()
    print(f"  largest difference in fp64: {err:.1e}")
    naive, tiled = (flash.io_bytes(1, 16, 4096, 128, kind) for kind in ("naive", "tiled"))
    print(f"  bytes at 4,096 tokens: naive {naive / 1e6:,.0f} MB, tiled {tiled / 1e6:,.0f} MB\n")


def show_precision() -> None:
    print("Step 4: fp8 against the seed\n")
    for run, base in X.fp8_pairs():
        a, b = X.fp8_record(run).final["val_bpb"], PX.record(base).final["val_bpb"]
        print(f"  {run:16s} {a:.4f} bits per byte, {a - b:+.4f} against {base}")
    print()


def show_many_gpus() -> None:
    print("Step 5: eight GPUs against the ring, data parallelism and ZeRO-3\n")
    m = X.gpu("collectives")
    ar = [r for r in m["rows"] if r["op"] == "all_reduce" and r["world"] > 1]
    cost = collectives.fit_cost(ar)
    print(
        f"  fitted ring: {cost.alpha * 1e6:.1f} us per round, {cost.beta / 1e9:.0f} GB/s per link"
    )
    for own in m["ring"][-1:]:
        lib = next(r for r in ar if r["world"] == own["world"] and r["bytes"] == own["bytes"])
        print(f"  {own['bytes'] / 1e9:.2f} GB on {own['world']} GPUs: own ring "
              f"{own['seconds'] * 1e3:.1f} ms, library {lib['seconds'] * 1e3:.1f} ms")  # fmt: skip
    d = X.gpu("ddp")["rows"]
    one = next(r["seconds"] for r in d if r["world"] == 1)
    for r in (r for r in d if r["world"] == 8):
        print(f"  data parallel on 8 GPUs, {r['kind']:15s}: {one / r['seconds']:.0%} of linear")
    z = X.gpu("zero")
    for r in z["rows"]:
        own_peak = (r["peak"] - r["memory_held_before"]) / 2**30
        print(f"  {r['kind']:13s}: step peak {own_peak:.1f} GiB per GPU")
    print()


def show_operations() -> None:
    print("Step 6: checkpoints and the monitor\n")
    for mtbf in (3600, 4 * 3600, 24 * 3600):
        print(
            f"  save 56 s, preemption every {mtbf / 3600:4.0f} h: interval {spot.young_daly(56, mtbf):,.0f} s"
        )
    log = json.loads((X.FIXTURES / "09" / "gpu" / "main-20261213-193630" / "log.json").read_text())
    alerts = monitor.watch(log["log"])
    for kind in ("loss spike", "slow step"):
        print(
            f"  chapter 09's main run, {kind}: steps {[a.step for a in alerts if a.kind == kind]}"
        )
    print()


if __name__ == "__main__":
    show_roofline()
    show_kernels()
    show_precision()
    show_many_gpus()
    show_operations()
