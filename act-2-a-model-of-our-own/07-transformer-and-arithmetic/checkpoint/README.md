# Checkpoint 07 · Transformer and Arithmetic

**Goal:** the memory forecast matches the measurement, the model solves modular addition, and patching finds the circuit; on the way, the KV cache changes only the cost, the documents model learned more than byte frequencies, and the recorded runs are the ones the code trains.

| Check | Measurement | Ground truth |
|---|---|---|
| Forecast | parameters, forward and training FLOPs, bytes of weights, gradients, AdamW state and activations, for the documents model and three variants (grouped-query with tied embeddings, the modular-addition model, biases): each forecast equals the measurement exactly | PyTorch's `FlopCounterMode`, the tensors autograd saves, the optimizer's state |
| KV cache | the same tokens and log-probabilities (to 1e-4) with and without a cache; the cache holds the forecast bytes; the FLOPs of both ways equal their forecasts, the cached ones under a fifth | the same model without a cache |
| Documents model | the upper end of the interval of the held-out loss on the customer's documents lies below the loss of the byte frequencies | the customer's documents, never trained on |
| Modular addition | at least 99 percent of the pairs never seen are right, by the lower end of the Wilson interval; all training pairs right; every seed with weight decay above 99 percent, the run without weight decay below 50 percent with its training pairs all right | all 12,769 pairs |
| Circuit | the MLP at `=` restores at least 90 percent of the logit difference and no single head half of it; the neurons of the key frequencies at least 90 percent, all other neurons at most 10 percent; two to eight key frequencies; the logits restricted to them keep the loss below 0.01, without them the training pairs are worse than chance. As checks of the method, not findings: attention at `=` restores exactly 1 and the MLP at a and b exactly 0, as the one-layer architecture requires | clean and corrupted runs |
| Replay | the first steps of both recorded runs reproduce their logs, to the rounding another CPU brings | the training code |

```bash
make checkpoint CHAPTER=07
```

## What is really being checked

The forecasts are exact because they are counted per op of this implementation, not estimated: a rule of thumb such as "about 34 d bytes per token and layer" is the same count for another implementation. If a change to `lab.model.gpt` keeps one more tensor for the backward pass, the activation check fails until `activation_bytes` counts it; that is the point. The checks on the circuit do not ask for a particular frequency, which depends on the seed, only that the output depends on the components the Fourier explanation names and on nothing else.

Nothing in this chapter needs an API key or a GPU; training the recorded runs again (`uv run python scripts/train_chapter07.py`) takes about three and a half hours on four CPU cores.
