"""07.15 · Build session: the model and its arithmetic.

The branch ``stage/07-transformer-and-arithmetic`` builds ``lab.model`` in six commits. Check it
out with ``make stage CHAPTER=07``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the recorded runs in ``data/fixtures/07``, PyTorch
   as a dependency. Red tests.
2. The GPT: the byte data and modular addition, RMSNorm, RoPE, attention with a KV cache and
   grouped-query heads, SwiGLU, hook points.
3. The arithmetic: parameters, FLOPs, the state of a training run and its activations, each
   forecast from the config and measured by PyTorch; the sizing of the open-weight candidates.
4. Formats and generation: rounding to bf16, fp8 and integers, a quantized copy of a model;
   sampling with temperature, top-k and top-p, log-probabilities, the FLOPs of generation.
5. Training: the loops of both models and the recorded runs they wrote. The replay test is green.
6. The readout: Fourier basis, key frequencies, probes, activation patching, the restricted
   loss. The checkpoint is green.

This script is the acceptance run at the end: the forecasts against their measurements, the
documents model against the model without context, generation with and without the cache, and
the modular-addition model with its circuit.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/lessons/15-build-the-model.py

Everything runs on a CPU from the recorded runs. Training them again takes about three and a half hours on four cores:
``uv run python scripts/train_chapter07.py``.

Exercise: give the documents model grouped-query attention with one key/value head per two
query heads. Predict, before running anything, what changes in the parameters, the training
FLOPs, the activations and the KV cache, then check each prediction with ``compare`` and
``kv_cache_bytes``. The reference solution is the test ``test_the_counts_follow_the_textbook_rules``
in ``tests/test_model.py``: the cache shrinks by the group size, while the activations of this
implementation do not, because keys and values are repeated before the attention product.
"""

from __future__ import annotations

from lab.core.config import get_settings
from lab.core.stats import share
from lab.model import examples as ex
from lab.model.count import compare
from lab.model.generate import generate
from lab.model.interp import key_frequencies, patching


def show_arithmetic() -> None:
    print("Steps 2 and 3: the documents model, forecast against measurement (batch 8, seq 256)\n")
    for r in compare(ex.docs_model()[0].cfg, batch=8, seq=256):
        print(
            f"  {r.name:<18}{r.forecast:>16,}{r.measured:>16,}  {'equal' if r.error == 0 else f'{r.error:+.2%}'}"
        )
    print()


def show_model() -> None:
    model, rec = ex.docs_model()
    mean, lo, hi = ex.bootstrap(ex.tile_losses(model).tolist())
    print("Steps 4 and 5: the documents model on the customer's own documents\n")
    print(
        f"  {rec.config['steps']:,} steps; held-out {mean:.2f} bits per byte ({lo:.2f}-{hi:.2f}), without context {ex.unigram_bits():.2f}"
    )
    prompt = ex.prompt_ids("Error E-")
    a = generate(model, prompt, 80, cache=True, count_flops=True)
    b = generate(model, prompt, 80, cache=False, count_flops=True)
    print(
        f"  generation: same tokens {a.tokens == b.tokens}, FLOPs {a.flops:,} with the cache, {b.flops:,} without\n"
    )


def show_circuit() -> None:
    model, run, _ = ex.grok_model()
    right, n = ex.accuracy(model, run.task)
    print("Step 6: modular addition and its circuit\n")
    print(f"  test pairs right: {share(right, n)}; key frequencies {key_frequencies(model)}")
    for p in patching(model, run.task):
        if p.component.startswith(("attention", "MLP", "neurons of all", "all other")):
            print(
                f"  patch {p.component:<32} restores {p.restored:6.2f} ({p.low:.2f} to {p.high:.2f})"
            )


def main() -> None:
    print(f"Mode: {get_settings().mode.value} (no API calls in this chapter)\n")
    show_arithmetic()
    show_model()
    show_circuit()


if __name__ == "__main__":
    main()
