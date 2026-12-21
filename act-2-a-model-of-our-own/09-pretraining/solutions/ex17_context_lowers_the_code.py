"""Exercise 09.17: how much likelier the fact in the context makes the code.

At 1,024 tokens the main run needs 0.8 bits for the code with the fact in the context and 30.0
without it: the context lowers the code's cost by 29.2 bits, a factor of 2^29.2, about 600
million, in probability. At 2,048 tokens, the end of its training windows, the gain falls to 27.5
bits and only 35 of 64 codes are written out: the code is still far likelier than without the
fact, but often no longer the likeliest continuation at every one of its tokens.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex17_context_lowers_the_code.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex


def main() -> None:
    gains = {}
    for r in ex.gpu_run("main")["final"]["context"]["recall"]:
        gains[r["length"]] = r["bits_without"] - r["bits"]
        print(
            f"{r['length']:>5} tokens: {r['bits']:.1f} bits with the fact, {r['bits_without']:.1f} "
            f"without; gain {gains[r['length']]:.1f} bits, a factor of {2 ** gains[r['length']]:.1e}; "
            f"codes written {r['hits']}/{r['n']}"
        )
    assert max(gains, key=gains.get) == 1024 and gains[2048] < gains[1024]


if __name__ == "__main__":
    main()
