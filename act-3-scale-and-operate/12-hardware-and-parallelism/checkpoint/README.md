# Checkpoint 12 · Hardware and Parallelism

**Goal:** the chapter's models of the hardware are bounds and predictions that the recordings confirm: the roofline bounds every measured kernel and decode step, the memory planner counts what a training step keeps, the parallel code computes what one process computes, fp8 costs less than a change of seed, and the monitor and the checkpoint interval read chapter 09's run correctly.

| Check | Measurement | Ground truth |
|---|---|---|
| Tiled attention | the online softmax equals naive attention to rounding at lengths that are and are not multiples of the block, and never holds more than one block of scores | naive attention in fp64 |
| Memory planner | the activations and casts it predicts for a training step under bf16 autocast equal, byte for byte, what autograd saves; ZeRO-3 divides the states by the number of GPUs | autograd's saved tensors |
| Parallel code | the ring all-reduce, data parallelism with and without overlap, ZeRO-3 sharding and the tensor-parallel MLP give the losses and gradients of one process | one process on the same data, two CPU processes |
| Roofline | a decode step of the customer's model is memory-bound at every batch and context the lessons use; the floor of a token's cost falls with the batch | the datasheet |
| fp8 | with a scale per tensor, each paired difference to full precision is smaller than the smallest difference between two seeds; without scales, more than ten times that | three seeds of chapter 09's run, paired on the same validation text |
| Monitor and checkpoints | the slow-step rule finds all eight saves of chapter 09's main run and no alarm fires on a healthy run; Young and Daly's interval has a lower overhead than half or twice it | chapter 09's logs |
| Measured roofline | every copy, matrix product and decode step on the H100 is slower than its bound; tiled attention beats naive attention from 2,048 tokens and moves fewer bytes; the fused normalization is more than five times faster than the eager one at the largest size | recorded H100 run, the datasheet |
| Profiles | a decode step keeps the GPU busy for less than half of its time; TF32 and `torch.compile` more than double the MFU of chapter 09's training step | recorded H100 profiles |
| Eight GPUs | the fitted ring predicts every all-reduce from 64 MB on 2 and 4 GPUs within 30 percent and is beaten on 8; the library beats the own ring; data parallelism keeps more than 85 percent of linear scaling; ZeRO-3 lowers the peak per GPU, and the planner stays below both peaks | recorded run on eight H100 |

```bash
make checkpoint CHAPTER=12
```

## What is really being checked

No check asks for a particular speed, because speeds change with every driver and library. Each asks that a model of the hardware holds in the direction it claims: a bound is never beaten, a planner's count equals autograd's, parallel code equals the sequential computation, and a profile's split explains the step it was taken from. The measured checks read recorded GPU runs, so they hold the lessons' claims to the data the lessons show, not to a new run on different hardware.

Nothing here needs an API key or a GPU. The fp8 runs are trained again with `uv run python scripts/train_chapter12.py`; the GPU measurements need the workflow *Train on GPU* with the plans `hw-bench` and `hw-multi` (`docs/gpu-providers.md`).
