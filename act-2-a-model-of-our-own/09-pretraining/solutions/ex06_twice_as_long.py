"""Exercise 09.6: the model continued at 1,024 tokens, asked at 2,048.

The raised base was chosen so that 1,024 positions reach the angles 256 reached in
pretraining. At 2,048 the slowest pairs go twice as far as the model ever saw in its
continuation: the same situation as the base model at 512, one step up. The solution asks the
model 64 times at 2,048 tokens and prints the share with its interval next to the recorded
share at 1,024 and that of the base model at 1,024. The assertion holds only what the
geometry predicts: recall at 2,048 does not exceed recall at 1,024.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex06_twice_as_long.py
"""

from __future__ import annotations

from dataclasses import replace

from lab.core.stats import share
from lab.model.gpt import GPT
from lab.pretrain import context, data
from lab.pretrain import examples as ex


def main() -> None:
    rec = ex.record("ctx-base")
    trained = rec.model()
    model = GPT(replace(trained.cfg, max_seq=2048))
    model.load_state_dict(trained.state_dict())
    model.eval()
    filler = data.val_head_tokens().tolist()  # the held-out text of the recorded test
    r = context.recall(model, filler, 2048, n=64)
    table = ex.recall_table()
    at_1024 = {name: rows[-1] for name, rows in table.items()}
    print(
        f"raised base at 2,048: {share(r.hits, r.n)}, {r.bits:.1f} bits vs {r.bits_without:.1f} without the fact"
    )
    print(f"raised base at 1,024: {share(at_1024['ctx-base']['hits'], at_1024['ctx-base']['n'])}")
    print(
        f"base model at 1,024: {share(at_1024['opt-muon-0.02']['hits'], at_1024['opt-muon-0.02']['n'])}"
    )
    assert r.hits <= at_1024["ctx-base"]["hits"]


if __name__ == "__main__":
    main()
