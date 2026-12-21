# Checkpoint 14 · Inference Efficiency

**Goal:** the levers of this chapter work as the lessons say, and what they cost in reliability is measured: rounding and speculative decoding are implemented correctly, the production engine meets the customer's ticket objective, the formats the design doc allows lose nothing the measurement can see, the simulator predicts the engine up to its limit, and the price per million tokens is stated only where the objectives hold.

| Check | Measurement | Ground truth |
|---|---|---|
| Rounding | every weight within half a step of its integer; smaller groups confine outliers; GPTQ at least halves the output's error on correlated inputs | the exact weights and inputs |
| Speculative decoding | the same tokens as plain decoding without sampling; with sampling, an accepted or replaced token follows the model's distribution | plain decoding; a known distribution |
| Ticket objective | all 64 recorded tickets within 10 seconds on each idle GPU, the H100's step at least ten times faster than chapter 13's reference implementation | the recorded runs |
| Reliability per format | FP8 and INT8: the paired difference to bf16 in pass^k contains zero for k = 1, 2, 4, 8 and excludes a loss of five points, and their pass rates per task scatter no more than sampling alone makes them; INT4's scatter more, and it hits the step limit more than twice as often as bf16 | 64 tasks, 32 trials per format, judged by the verifier of chapter 05 |
| Silent failure | the judge fitted on bf16 accepts at most 5 percent of wrong results from every rounded model; nearly all it accepts are single tickets, less than 2 percent of the installer batches | the verifier |
| Simulator | within the engine's limit: cached share within one point, tokens per second within 2 percent, median time per token within 25 percent; the same verdict on the objectives at every measured load | the engine's recorded loads on an H100 and an L40S |
| Price at the objective | an L40S at 32 times the load and an H100 at 64 times keep every objective and cost less per million tokens than the API with every class priced; at the customer's own load, and for chat and tickets alone, the API is cheaper | measured loads, list prices |

```bash
make checkpoint CHAPTER=14
```

## What is really being checked

The first two checks test code against exact answers. The others hold the chapter's claims to its recordings, so a claim that no longer follows from the data fails. The check on reliability is deliberately two-sided: a difference whose interval contains zero proves little if the interval is wide, so the interval also has to exclude a loss of five points. INT4 with calibration does not pass that second condition, which is one reason why the design doc does not choose it.

Nothing here needs an API key or a GPU. The GPU measurements need the workflow *Train on GPU* with the plan `ie-bench` (`docs/gpu-providers.md`); the simulations are recorded again with `uv run python scripts/simulate_chapter14.py`.
