"""The memory planner: what one training step of a model holds on a GPU, before it runs.

A training step holds four things:

- **weights**: the master copy, fp32 in mixed-precision training (4 bytes per parameter), plus
  the bf16 copies that autocast makes of every matrix for the forward pass and keeps for the
  backward pass (2 bytes per matrix parameter);
- **gradients**: one per trainable parameter, in the master's precision;
- **optimizer state**: AdamW keeps two fp32 moments (8 bytes per trainable parameter), Muon one
  momentum (4 bytes per matrix parameter), and AdamW for the rest;
- **activations**: what autograd saves in the forward pass for the backward pass. They grow with
  the tokens of the step, and activation checkpointing trades them for a second forward pass:
  only each block's input is kept, and one block's activations at a time are rebuilt.

``gpt_step`` is the plan for the lab's own model (``lab.model.gpt``) under bf16 autocast, op by op
(``ACTIVATIONS`` lists what each saves); ``saved_bytes`` measures the same thing with autograd's
hooks, on any model. ``finetune`` plans the customer's model under LoRA or full fine-tuning,
and ``zero`` divides a plan over the GPUs of a data-parallel group at each ZeRO stage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

GIB = 2**30

# What autograd saves per token and layer in ``lab.model.gpt`` under bf16 autocast, in bytes, for
# width d, MLP width f and h heads (read from the saved tensors of one step, lesson 12.10):
ACTIVATIONS = {
    "two norms: input, 1/rms and output in fp32": "2 (8 d + 4)",
    "bf16 casts of the normed input for q, k, v and o": "8 d",
    "q and k in fp32 before their norm, with 1/rms per head": "8 d + 8 h",
    "q, k, v and the output of the fused attention, bf16, and its log-sum-exp": "8 d + 4 h",
    "MLP: two input casts, gate, up, SiLU and product in bf16": "4 d + 8 f",
}


def gpt_activation_bytes(cfg, tokens: int) -> float:
    """Saved bytes of the layers and the head for ``tokens`` tokens (the sum of ``ACTIVATIONS``,
    plus the head: token ids and targets, the final norm, the bf16 input cast, bf16 logits
    and the fp32 logits after the soft cap)."""
    raise NotImplementedError


@dataclass(frozen=True)
class Plan:
    weights: float
    casts: float  # bf16 copies of the matrices kept by autocast
    grads: float
    optimizer: float
    activations: float
    transient: float  # the largest temporary of the backward pass (the logits' gradient)

    @property
    def states(self) -> float:
        raise NotImplementedError

    @property
    def peak(self) -> float:
        """Activations are freed as the gradients are written: the peak is the larger of the
        start of the backward pass (all activations and the logits' gradient) and its end (all
        gradients)."""
        raise NotImplementedError

    def gib(self) -> dict[str, float]:
        raise NotImplementedError


def gpt_step(
    cfg, batch: int, seq: int, optimizer: str = "muon", checkpointing: bool = False
) -> Plan:
    """The plan of one step of the lab's GPT in mixed precision (fp32 master, bf16 autocast).

    With ``checkpointing`` the forward pass keeps only each block's input (fp32) and the head;
    the backward pass rebuilds one block at a time, with its activations and its weights' bf16
    casts, which the plan counts as part of the transient."""
    raise NotImplementedError


def _no_layers(cfg):
    raise NotImplementedError


def finetune(
    params: float,
    method: str,
    tokens: int,
    act_per_token: float,
    trainable_share: float = 0.01,
    vocab: int = 0,
) -> Plan:
    """A fine-tuning step of an open-weight model (a calculation).

    ``full``: fp32 master weights, bf16 casts, fp32 gradients and AdamW moments, 18 bytes per
    parameter. ``lora``: frozen bf16 weights and the adapters (``trainable_share`` of the
    parameters) in fp32 with their gradients and moments. ``act_per_token``: the saved bytes per
    token, measured once on the model (``saved_bytes``), with or without checkpointing.
    """
    raise NotImplementedError


def zero(plan: Plan, gpus: int, stage: int) -> Plan:
    """One GPU's share of a plan in a data-parallel group (ZeRO): stage 1 shards the optimizer
    state, stage 2 also the gradients, stage 3 also the weights (gathered one block at a
    time, which this calculation leaves out). Activations are each GPU's own."""
    raise NotImplementedError


def saved_bytes(model, step) -> int:
    """Bytes of every tensor autograd saves while ``step()`` runs a forward pass and returns the
    loss, each storage counted once, the model's parameters and buffers left out (the autocast
    copies of the weights are new storages and count)."""
    raise NotImplementedError


def forward_loss(
    model, x: torch.Tensor, y: torch.Tensor, checkpointing: bool = False
) -> torch.Tensor:
    """The training loss of ``lab.model.gpt.GPT`` as its own forward pass computes it, with each
    block optionally under activation checkpointing (only the block's input is saved; the block
    runs again in the backward pass)."""
    raise NotImplementedError
