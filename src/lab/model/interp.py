"""Reading the modular-addition model: Fourier basis, key frequencies, probes, activation patching.

The trained model computes ``(a + b) mod p`` with rotations: it embeds each number as cosines
and sines of a few frequencies, combines them in the MLP into ``cos(w (a + b))`` and
``sin(w (a + b))``, and reads the answer off with the unembedding (Nanda et al., 2023). Each
function here gives one kind of evidence for that claim: what the weights look like (Fourier
norms), what the activations encode (probes), and what the output depends on (patching).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lab.model.data import ModularAddition
from lab.model.gpt import GPT


def fourier_basis(p: int) -> torch.Tensor:
    """Orthonormal rows: the constant, then cos and sin of frequency k for k = 1 .. p // 2."""
    x = torch.arange(p, dtype=torch.float64)
    rows = [torch.ones(p, dtype=torch.float64)]
    for k in range(1, p // 2 + 1):
        rows += [torch.cos(2 * math.pi * k * x / p), torch.sin(2 * math.pi * k * x / p)]
    basis = torch.stack(rows)
    return (basis / basis.norm(dim=1, keepdim=True)).float()


def freq_of(row: int) -> int:
    """The frequency of a row of ``fourier_basis``: 0 for the constant, k for cos and sin."""
    return (row + 1) // 2


def frequency_norms(w: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Norm of a ``(p, d)`` embedding in each frequency, cos and sin together: shape p // 2 + 1."""
    coef = basis @ w  # (p, d): one row per basis vector
    power = coef.pow(2).sum(1)
    k = torch.tensor([freq_of(i) for i in range(len(power))])
    return torch.zeros(int(k.max()) + 1).index_add_(0, k, power).sqrt()


def key_frequencies(model: GPT, share: float = 0.9) -> list[int]:
    """The fewest frequencies that hold ``share`` of the embedding's squared norm (constant
    left out), largest first."""
    p = model.cfg.vocab - 1
    norms = frequency_norms(model.embed.weight.detach()[:p], fourier_basis(p))[1:].pow(2)
    order = norms.argsort(descending=True)
    total, keys = norms.sum(), []
    for i in order.tolist():
        keys.append(i + 1)
        if norms[order[: len(keys)]].sum() >= share * total:
            break
    return keys


def capture(model: GPT, x: torch.Tensor, names: list[str]) -> dict[str, torch.Tensor]:
    """Activations at the given hook points (``lab.model.gpt``) for a batch."""
    store: dict[str, torch.Tensor] = {}

    def keep(name):
        def fn(t):
            store[name] = t.detach().clone()

        return fn

    with torch.no_grad():
        model(x, hooks={n: keep(n) for n in names})
    return store


# --- probes ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    """A linear probe: how much of a target the activations at one point encode."""

    point: str
    target: str
    r2_train: float
    r2_test: float


def fit_probe(acts: torch.Tensor, target: torch.Tensor, train: torch.Tensor, test: torch.Tensor):
    """Least squares from activations (with a bias) to a target; R^2 on the train and test pairs."""
    a = torch.cat([acts, torch.ones(len(acts), 1)], dim=1).double()
    t = target.double()
    w = torch.linalg.lstsq(a[train], t[train]).solution

    def r2(idx):
        resid = (a[idx] @ w - t[idx]).pow(2).sum()
        return 1 - (resid / (t[idx] - t[idx].mean(0)).pow(2).sum()).item()

    return r2(train), r2(test)


def probe_targets(task: ModularAddition, k: int) -> dict[str, torch.Tensor]:
    """cos and sin of frequency k for a, for b, and for their sum."""
    x, _ = task.all_pairs()
    a, b = x[:, 0].double(), x[:, 1].double()
    w = 2 * math.pi * k / task.p
    return {
        "a": torch.stack([torch.cos(w * a), torch.sin(w * a)], 1),
        "b": torch.stack([torch.cos(w * b), torch.sin(w * b)], 1),
        "a+b": torch.stack([torch.cos(w * (a + b)), torch.sin(w * (a + b))], 1),
    }


def probes(model: GPT, task: ModularAddition, k: int) -> list[Probe]:
    """Probe the residual stream at ``=`` before the MLP and after it, and the embedding of a,
    for cos and sin of frequency k of a, b and a + b."""
    x, _ = task.all_pairs()
    acts = capture(model, x, ["embed", "block0.resid_mid", "block0.resid_post"])
    points = {
        "embedding of a": acts["embed"][:, 0],
        "before the MLP at =": acts["block0.resid_mid"][:, -1],
        "after the MLP at =": acts["block0.resid_post"][:, -1],
    }
    train, test = task.split()
    out = []
    for point, act in points.items():
        for target, values in probe_targets(task, k).items():
            out.append(Probe(point, target, *fit_probe(act, values, train, test)))
    return out


# --- activation patching --------------------------------------------------------------------


def corrupted_pairs(task: ModularAddition, n: int, seed: int = 0, operand: int = 1):
    """``n`` test pairs (a, b) and corrupted twins with a different answer: (a, b') for
    ``operand`` 1, (a', b) for 0."""
    gen = torch.Generator().manual_seed(seed)
    x, y = task.all_pairs()
    _, test = task.split()
    pick = test[torch.randperm(len(test), generator=gen)[:n]]
    clean = x[pick]
    shift = torch.randint(1, task.p, (n,), generator=gen)
    corrupt = clean.clone()
    corrupt[:, operand] = (clean[:, operand] + shift) % task.p
    return clean, corrupt, y[pick], (y[pick] + shift) % task.p


def logit_diff(model: GPT, x: torch.Tensor, right, wrong, hooks=None) -> torch.Tensor:
    """Logit of the right answer minus logit of the corrupted answer at ``=``, per pair."""
    p = model.cfg.vocab - 1
    with torch.no_grad():
        logits = model(x, hooks=hooks).logits[:, -1, :p]
    idx = torch.arange(len(x))
    return logits[idx, right] - logits[idx, wrong]


def patch_hook(clean: torch.Tensor, position: int | None = None, mask=None):
    """A hook that writes the clean activation into the corrupted run, at one position or all,
    and with ``mask`` only on some units of the last axis."""

    def fn(t):
        t = t.clone()
        sel = (slice(None), position) if position is not None else (slice(None),)
        if t.dim() == 4:  # attention heads: (batch, heads, seq, d_head), mask selects heads
            sel = (slice(None), slice(None), position)
        if mask is None:
            t[sel] = clean[sel]
        elif t.dim() == 4:
            t[:, mask, position] = clean[:, mask, position]
        else:
            t[sel + (mask,)] = clean[sel + (mask,)]
        return t

    return fn


@dataclass(frozen=True)
class Patch:
    component: str
    restored: float  # share of the clean logit difference that patching restores
    low: float = 0.0  # 95 percent interval from resampling the pairs
    high: float = 0.0


def neuron_frequencies(model: GPT, task: ModularAddition, share: float = 0.85) -> torch.Tensor:
    """For every MLP neuron at ``=``: the frequency that explains at least ``share`` of the
    variance of its activation over all pairs, or 0 if none does."""
    x, _ = task.all_pairs()
    acts = capture(model, x, ["block0.mlp_hidden"])["block0.mlp_hidden"][:, -1]  # (p*p, hidden)
    p = task.p
    grid = acts.T.reshape(-1, p, p)  # neuron, a, b
    basis = fourier_basis(p)
    coef = basis @ grid @ basis.T  # 2D Fourier coefficients per neuron
    power = coef.pow(2)
    power[:, 0, 0] = 0  # the mean is no frequency
    total = power.sum((1, 2)).clamp_min(1e-12)
    f = torch.tensor([freq_of(i) for i in range(p)])
    best = torch.zeros(len(grid), dtype=torch.long)
    best_share = torch.zeros(len(grid))
    for k in range(1, p // 2 + 1):
        rows = (f == 0) | (f == k)
        s = power[:, rows][:, :, rows].sum((1, 2)) / total
        better = s > best_share
        best[better], best_share[better] = k, s[better]
    return torch.where(best_share >= share, best, torch.zeros_like(best))


def patching(
    model: GPT, task: ModularAddition, n: int = 512, seed: int = 0, operand: int = 1
) -> list[Patch]:
    """Patch each component from clean runs into corrupted ones and measure the restored share
    of the logit difference: 1 means the component carries everything that changed, 0 nothing.
    ``operand`` says which number the corrupted runs change: 1 for b, 0 for a."""
    clean, corrupt, right, wrong = corrupted_pairs(task, n, seed, operand)
    name = "ab"[operand]
    points = [
        "embed",
        "block0.attn_heads",
        "block0.attn_out",
        "block0.mlp_hidden",
        "block0.mlp_out",
    ]
    acts = capture(model, clean, points)
    base = logit_diff(model, corrupt, right, wrong)
    full = logit_diff(model, clean, right, wrong)
    gen = torch.Generator().manual_seed(seed)
    resamples = torch.randint(0, n, (1000, n), generator=gen)

    def measure(component: str, hooks) -> Patch:
        patched = logit_diff(model, corrupt, right, wrong, hooks)
        share = ((patched.mean() - base.mean()) / (full.mean() - base.mean())).item()
        boot = (patched[resamples].mean(1) - base[resamples].mean(1)) / (
            full[resamples].mean(1) - base[resamples].mean(1)
        )
        lo, hi = boot.quantile(torch.tensor([0.025, 0.975])).tolist()
        return Patch(component, share, lo, hi)

    def at(point: str, position, mask=None):
        return {point: patch_hook(acts[point], position, mask)}

    rows = [
        measure(f"embedding of {name}", at("embed", operand)),
        measure("attention output at =", at("block0.attn_out", 2)),
        measure("MLP output at =", at("block0.mlp_out", 2)),
        measure("MLP output at a and b", at("block0.mlp_out", slice(0, 2))),
    ]
    for h in range(model.cfg.n_heads):
        mask = torch.zeros(model.cfg.n_heads, dtype=torch.bool)
        mask[h] = True
        rows.append(measure(f"head {h} at =", at("block0.attn_heads", 2, mask)))
    freqs = neuron_frequencies(model, task)
    for k in sorted(set(freqs.tolist()) - {0}):
        rows.append(measure(f"neurons of frequency {k}", at("block0.mlp_hidden", 2, freqs == k)))
    rows.append(measure("neurons of all key frequencies", at("block0.mlp_hidden", 2, freqs > 0)))
    rows.append(measure("all other neurons", at("block0.mlp_hidden", 2, freqs == 0)))
    return rows


def _sum_directions(task: ModularAddition, keys: list[int]) -> torch.Tensor:
    """Orthonormal directions over all pairs, one row each: cos and sin of w(a + b) for every
    key frequency, as in the reference implementation of Nanda et al."""
    x, _ = task.all_pairs()
    s = (x[:, 0] + x[:, 1]).double()
    rows = []
    for k in keys:
        w = 2 * math.pi * k / task.p
        rows += [torch.cos(w * s), torch.sin(w * s)]
    if not rows:
        return torch.zeros(0, len(s), dtype=torch.float64)
    d = torch.stack(rows)
    return d / d.norm(dim=1, keepdim=True)


def _pair_logits(model: GPT, task: ModularAddition) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = task.all_pairs()
    with torch.no_grad():
        logits = model(x).logits[:, -1, : task.p].double()
    return logits, y


def restricted_loss(model: GPT, task: ModularAddition, keys: list[int]) -> float:
    """Loss on all pairs when the logits keep only their components along cos and sin of
    w(a + b) for the key frequencies, plus the average logit of each answer over all pairs
    (the bias correction of the reference): the restricted loss of Nanda et al."""
    logits, y = _pair_logits(model, task)
    d = _sum_directions(task, keys)
    kept = d.T @ (d @ logits)
    kept = kept + (logits - kept).mean(0, keepdim=True)
    return F.cross_entropy(kept, y).item()


def excluded_loss(
    model: GPT, task: ModularAddition, keys: list[int], split: str = "train"
) -> float:
    """Loss on the training (or test) pairs when exactly those components are removed from the
    logits: the excluded loss of Nanda et al. If the training pairs were memorized, a lookup
    table would survive this; an algorithm built on the key frequencies does not."""
    logits, y = _pair_logits(model, task)
    d = _sum_directions(task, keys)
    rest = logits - d.T @ (d @ logits)
    idx = task.split()[0 if split == "train" else 1]
    return F.cross_entropy(rest[idx], y[idx]).item()
