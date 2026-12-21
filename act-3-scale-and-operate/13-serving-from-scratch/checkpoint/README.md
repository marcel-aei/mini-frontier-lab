# Checkpoint 13 · Serving from Scratch

**Goal:** the engine is correct and the simulator is worth what the lessons use it for: the paged engine computes what plain generation computes under every policy, the prefix cache finds exactly the shared blocks, the simulator schedules as the engine and predicts the engine's recorded loads, the memory calculation matches the measurement, and at the customer's own load the chat and the batches keep their objectives, while the tickets cannot at any load.

| Check | Measurement | Ground truth |
|---|---|---|
| Engine | every request's tokens equal greedy generation, batch by batch and continuously, with and without the prefix cache, and when a small cache forces preemption and recomputation | `lab.model.generate` on the same model |
| Prefix cache | it finds exactly the full blocks two prompts share, and an agent's later turn finds its whole history but the last, partly filled block | the tokens themselves |
| Scheduling | with the same clock, the simulator admits, serves and finishes every request at the same step as the engine, and its steps have the same shapes | the engine on a tiny model |
| Step-time model | fitted on the engine's measured steps, its median error is below 10 percent; a step costs a fixed time, a time per prefill and a time that grows with the context read | the H100 step grid |
| Memory | the measured cache of the customer's model per sequence lies within 15 percent of the calculation; blocks fit more than three times as many sequences as a reservation | the H100 measurement |
| Simulator | on the loads x1 and x8, which its model was not fitted on, reply tokens per second within 5 percent of the engine's, the 99th percentile of the first token within 25 percent | the engine's recorded runs on the H100 |
| Little's law | in the simulated peak hour, every class's mean number in flight is within 5 percent of its arrival rate times its mean latency | the simulated trace |
| Objectives | at the customer's load on one H100 the chat and the batches keep their objective for 99 percent; more than 1 percent of the recorded tickets write too many tokens for theirs on an idle GPU, so it holds at no load; the chat's 99th percentile to the first token does not fall by more than 5 percent as the load grows | the simulated peak hours |

```bash
make checkpoint CHAPTER=13
```

## What is really being checked

The engine's checks compare it with plain generation token for token, so a paged cache, a shared prefix or a preemption that changes a single token fails. The simulator's checks hold it to the engine's recorded runs, on loads its step-time model was not fitted on, because a simulator that agrees only with its own fit proves nothing. No check asks for a particular speed: the recordings say what one H100 did, and the checks ask that the lessons' claims follow from them.

Nothing here needs an API key or a GPU. The GPU measurements need the workflow *Train on GPU* with the plan `sv-bench` (`docs/gpu-providers.md`); the simulations are recorded again with `uv run python scripts/simulate_chapter13.py`.
