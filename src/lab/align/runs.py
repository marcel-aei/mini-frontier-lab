"""The plan of chapter 11's recorded CPU runs: every record in ``data/fixtures/11`` must carry
the configuration written here (the checkpoint checks it)."""

from __future__ import annotations

from lab.align import preference as P
from lab.align import sae as S

INIT = "sft-anthropic"  # chapter 10's distilled card model: the policy whose failures are ranked


def plan() -> dict:
    return {
        "rm": P.RMRun("rm", INIT),
        "dpo": P.DPORun("dpo", INIT),
        "dpo-lr5e-6": P.DPORun("dpo-lr5e-6", INIT, lr=5e-6),
        "dpo-beta0.5": P.DPORun("dpo-beta0.5", INIT, beta=0.5),
        "dpo-nll": P.DPORun("dpo-nll", INIT, nll=1.0),
        "sae": S.SAERun(),
    }


def run(name: str):
    """Train one planned run; returns its record and, for the SAE, the autoencoder."""
    cfg = plan()[name]
    if isinstance(cfg, P.RMRun):
        return P.reward_model(cfg)
    if isinstance(cfg, P.DPORun):
        return P.dpo(cfg)
    return S.record(cfg)
