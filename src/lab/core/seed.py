"""Ein Seed für alles, damit jede Messung reproduzierbar ist."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 0) -> np.random.Generator:
    """Setzt Python-, NumPy- (und falls installiert Torch-)Seeds und gibt einen Generator zurück."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # Torch kommt erst in Akt II dazu
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)
