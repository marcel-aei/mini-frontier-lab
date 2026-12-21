"""Record lesson 10.11's merges: the straight lines between the chapter's models.

    uv run python scripts/merge_chapter10.py

Needs the weights of ``sft-anthropic`` and ``grpo`` in ``data/fixtures/10`` and chapter 09's base.
"""

import json
import platform

import torch

from lab.posttrain import merge as M
from lab.posttrain import train as T

torch.set_num_threads(1)
out = {"synthetic": False, "kind": "merges of recorded models",
       "data": "1,000 evaluation cards of the synthetic customer; FineWeb-Edu held-out rows",
       "meta": {"machine": platform.machine(), "torch": torch.__version__}, "lines": [], "split": T.split()}  # fmt: skip
for (a, b), lams in M.LINES.items():
    rows = M.line(a, b, lams)
    for r in rows:
        print(a, "->", b, r, flush=True)
    out["lines"].append({"from": a, "to": b, "rows": rows})
M.PATH.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", M.PATH)
