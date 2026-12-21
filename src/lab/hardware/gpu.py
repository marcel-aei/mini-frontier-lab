"""Chapter 12's GPU runs: what the workflow *Train on GPU* can start (``PLANS``), and the models
they measure. Nothing here starts a machine; ``scripts/hardware_gpu.py`` runs on it.

* ``hw-bench``, one H100: matrix multiplications in bf16 and fp8 and copies (the roofline), a
  normalization and attention with and without the hand-written kernels, decode steps of the
  customer's model at every batch size, one replayed GRPO sampling step, profiles of a training
  and a decode step, and the peak memory of training steps against the planner;
* ``hw-multi``, eight H100 in one machine: the collectives at 2, 4 and 8 GPUs, the course's ring
  against the library's, data-parallel training at 1 to 8 GPUs with the course's DDP and
  PyTorch's, and the memory per GPU of the course's ZeRO-3 against plain data parallelism.
"""

from __future__ import annotations

from lab.model.gpt import GPTConfig
from lab.pretrain.gpu import Plan, gpu_model

PLANS = {
    "hw-bench": Plan("hw-bench", "g2-standard-8", 2.0,
                     "roofline, kernels, decode, profiles and memory on one GPU",
                     elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
    "hw-multi": Plan("hw-multi", "a3-highgpu-8g", 1.0,
                     "collectives, DDP scaling and ZeRO-3 memory on eight GPUs",
                     elsewhere=(("nebius", "gpu-h100-sxm/8gpu-128vcpu-1600gb"),)),
}  # fmt: skip

# The customer's model of chapter 10 and its GRPO stage as published (lab.posttrain.gpu.REVISIONS)
CUSTOMER_MODEL = "Qwen/Qwen3.5-2B"
GRPO_MODEL = "MarcelDeSutter/mini-frontier-lab-qwen-grpo"


def main_model() -> GPTConfig:
    """Chapter 09's main run: depth 20, width 1,280, 436 M parameters, context 2,048."""
    return gpu_model(20)


def memory_models() -> dict[str, GPTConfig]:
    """The lab's GPTs whose training steps the planner predicts (lesson 12.10)."""
    return {"d12": gpu_model(12), "d20": gpu_model(20), "d26": gpu_model(26)}
