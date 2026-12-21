"""Interview exercise 13 (without AI): reference solution, for comparing afterwards.

1. An endpoint receives 30 requests per second, each stays 4 seconds on average and holds 3,000
   tokens of cache at 128 kB per token. How many requests are in flight, how much cache do they
   hold, and does it fit into 60 GB?
2. Write a continuous-batching scheduler in plain Python. Requests have an arrival step, a prompt
   length and an output length; the cache has a budget of blocks of 16 tokens. In every step,
   each running sequence decodes one token and takes a new block when its last one is full; when
   no block is free, the sequence admitted last is preempted (its blocks freed, its prompt and
   tokens computed again later). Then waiting requests are admitted in arrival order while their
   prompt's blocks fit. Return the step at which each request finishes.
3. Ten requests arrive together: five want 10 output tokens, five want 100. Batch by batch, a
   static batch of ten runs until the longest is done. What share of its places are empty over
   the run, and how many steps does a continuous batch need for the same requests if five more
   requests of 10 tokens arrive at step 10?
4. Every request starts with the same 1,000-token system prompt, followed by 200 tokens of its
   own. With blocks of 16 tokens and a prefix cache, what share of the prefill does the cache
   save for the second request onwards?
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# 1. Little's law: L = lambda W = 30 x 4 = 120 in flight; 120 x 3,000 x 128 kB = 46 GB < 60 GB.
in_flight = 30 * 4
cache_gb = in_flight * 3000 * 128e3 / 1e9  # 46.08: it fits, with 14 GB to spare


# 2. The scheduler. A step: grow every running sequence by one token (preempting from the back
# when blocks run out), then admit from the front of the queue while the prompt fits.
@dataclass
class Req:
    id: int
    arrival: int
    prompt: int
    output: int
    done: int = 0  # tokens generated
    blocks: int = 0
    finished: int | None = None
    order: int = field(default=0, compare=False)


def blocks_for(tokens: int, block: int = 16) -> int:
    return math.ceil(tokens / block)


def serve(
    reqs: list[Req], budget: int, block: int = 16, max_steps: int = 100_000
) -> dict[int, int]:
    pending = sorted(reqs, key=lambda r: (r.arrival, r.id))
    waiting: list[Req] = []
    running: list[Req] = []
    free, step = budget, 0
    while (pending or waiting or running) and step < max_steps:
        while pending and pending[0].arrival <= step:
            waiting.append(pending.pop(0))
        for r in list(running):  # decode one token each, oldest first
            if r not in running:
                continue
            need = blocks_for(r.prompt + r.done + 1, block) - r.blocks
            while need > free and running:
                victim = running.pop()  # the one admitted last
                free += victim.blocks
                victim.blocks, victim.done = 0, 0  # recompute: prompt and tokens again
                waiting.insert(0, victim)
                if victim is r:
                    break
            if r not in running:
                continue
            free -= need
            r.blocks += need
            r.done += 1
            if r.done == r.output:
                r.finished = step
                running.remove(r)
                free += r.blocks
                r.blocks = 0
        while waiting and blocks_for(waiting[0].prompt, block) <= free:
            r = waiting.pop(0)
            r.blocks = blocks_for(r.prompt, block)
            free -= r.blocks
            running.append(r)  # its prefill runs in this step; decoding starts with the next
        step += 1
    return {r.id: r.finished for r in reqs}


# 3. Static: ten places for 100 decode steps, 5 x 10 + 5 x 100 = 550 used: 45 percent empty.
# Continuous: the five late ones take the places freed after step 10 and finish 11 steps later,
# long before the 100-token requests: one prefill step and 100 decode steps, 101 in all, where
# static batching would need 112 (the late five wait for the whole first batch, then need their
# own prefill and 10 decode steps).
static_empty = 1 - (5 * 10 + 5 * 100) / (10 * 100)
early = [Req(i, 0, 16, 10 if i < 5 else 100) for i in range(10)]
late = [Req(10 + i, 10, 16, 10) for i in range(5)]
finish = serve(early + late, budget=10_000)
continuous_steps = max(finish.values()) + 1

# 4. 1,000 shared tokens are 62 full blocks (992 tokens); the last 8 shared tokens share a block
# with the request's own tokens and are computed again. Saved: 992 of 1,200 prefill tokens.
saved = (1000 // 16 * 16) / 1200

if __name__ == "__main__":
    print(f"1. {in_flight} in flight, {cache_gb:.1f} GB of cache: fits into 60 GB")
    tight = serve([Req(i, 0, 64, 64) for i in range(4)], budget=20)
    print(
        f"2. four requests of 64 + 64 tokens on 20 blocks finish at steps {sorted(tight.values())}"
    )
    print(
        f"3. static batch {static_empty:.0%} empty; continuous: all fifteen in {continuous_steps} steps"
    )
    print(f"4. the prefix cache saves {saved:.1%} of each later prefill")
    assert in_flight == 120 and cache_gb < 60
    assert all(v is not None for v in tight.values())
    assert abs(static_empty - 0.45) < 1e-9 and continuous_steps == 101
    assert abs(saved - 992 / 1200) < 1e-12
