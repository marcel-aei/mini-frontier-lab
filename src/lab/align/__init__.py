"""Chapter 11: what the model should prefer and refuse, and where that lives inside it.

| Module | What it holds |
|---|---|
| ``preference`` | preference pairs from a model spec, a Bradley-Terry reward model, DPO |
| ``refusal`` | requests the customer forbids, each with a legitimate twin; the refusal check |
| ``sae`` | a TopK sparse autoencoder on the residual stream of the card model |

Recorded runs live in ``data/fixtures/11``.
"""
