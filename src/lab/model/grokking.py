"""Grokking: a one-layer transformer on modular addition, first memorizing, then generalizing.

The setup follows Nanda et al. (2023): p = 113, 30 percent of all pairs for training, full-batch
AdamW with weight decay 1, one layer, four heads, a ReLU MLP, learned positions, no norm. The
model first fits the training pairs and stays at chance on the rest; thousands of steps later,
with the training loss already near zero, the test accuracy jumps. Weight decay drives it: it
prefers the small, general solution over the large memorized one.

Besides the losses, the log records how the embedding's norm spreads over Fourier frequencies,
which shows the general circuit forming long before the test accuracy moves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from lab.model.data import ModularAddition
from lab.model.gpt import GPT, GPTConfig
from lab.model.interp import fourier_basis, frequency_norms


@dataclass(frozen=True)
class GrokRun:
    task: ModularAddition
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    steps: int = 25_000
    lr: float = 1e-3
    weight_decay: float = 1.0
    log_every: int = 100
    seed: int = 0
    init: str = "scaled"  # the initialization of the reference implementation of Nanda et al.
    bias: bool = True
    loss_dtype: str = "float64"

    def config(self) -> GPTConfig:
        return GPTConfig(
            vocab=self.task.vocab,
            d_model=self.d_model,
            n_layers=1,
            n_heads=self.n_heads,
            max_seq=3,
            d_ff=self.d_ff,
            norm="none",
            mlp="relu",
            pos="learned",
            bias=self.bias,
            init=self.init,
        )

    def to_dict(self) -> dict:
        return {**asdict(self), "model": self.config().to_dict()}


GROK_RUNS = {
    "full": GrokRun(ModularAddition()),
    "small": GrokRun(ModularAddition(p=59, train_frac=0.5), steps=6000),
    "tiny": GrokRun(
        ModularAddition(p=23, train_frac=0.5), d_model=32, d_ff=128, steps=300, log_every=50
    ),
}


def last_logits(model: GPT, x: torch.Tensor, hooks=None) -> torch.Tensor:
    """Logits at the position of ``=``, over the p answers (the ``=`` token itself excluded)."""
    p = model.cfg.vocab - 1
    return model(x, hooks=hooks).logits[:, -1, :p]


def evaluate(model: GPT, task: ModularAddition) -> dict:
    """Loss and accuracy on the training and the test pairs."""
    x, y = task.all_pairs()
    train, test = task.split()
    with torch.no_grad():
        logits = last_logits(model, x)
    out = {}
    for name, idx in (("train", train), ("test", test)):
        out[f"{name}_loss"] = F.cross_entropy(logits[idx], y[idx]).item()
        out[f"{name}_acc"] = (logits[idx].argmax(-1) == y[idx]).float().mean().item()
    return out


def train_grok(run: GrokRun, steps: int | None = None, report=None) -> tuple[GPT, list[dict]]:
    """Full-batch training from a fixed seed; returns the model and its log. The loss is
    computed in float64, as the comment in the reference's loss function asks for (its code
    casts to float32): in float32 the log-probability of a confidently memorized pair can only
    take multiples of about 1e-7, which gives loss spikes and poor gradients. ``report`` is called with every log row."""
    task = run.task
    torch.manual_seed(run.seed)
    model = GPT(run.config())
    opt = torch.optim.AdamW(
        model.parameters(), lr=run.lr, weight_decay=run.weight_decay, betas=(0.9, 0.98)
    )
    x, y = task.all_pairs()
    train, _ = task.split()
    xt, yt = x[train], y[train]
    basis = fourier_basis(task.p)
    log = []
    for step in range(steps if steps is not None else run.steps):
        lr = run.lr * min(1.0, (step + 1) / 10)  # ten steps of warmup
        for group in opt.param_groups:
            group["lr"] = lr
        loss = F.cross_entropy(last_logits(model, xt).to(getattr(torch, run.loss_dtype)), yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % run.log_every == 0 or step == 0:
            row = {"step": step + 1, **{k: round(v, 6) for k, v in evaluate(model, task).items()}}
            row["weight_norm"] = round(sum(p.pow(2).sum() for p in model.parameters()).item(), 3)
            norms = frequency_norms(model.embed.weight.detach()[: task.p], basis)
            row["embed_freq_norms"] = [round(v, 5) for v in norms.tolist()]
            log.append(row)
            if report:
                report(row)
    return model, log


def grok_step(log: list[dict], threshold: float = 0.99, key: str = "test_acc") -> int | None:
    """The first logged step at which ``key`` reaches ``threshold``."""
    for row in log:
        if row[key] >= threshold:
            return row["step"]
    return None
