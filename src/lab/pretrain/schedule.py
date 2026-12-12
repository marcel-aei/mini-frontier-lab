"""Learning-rate schedules: cosine, and warmup-stable-decay (WSD).

Cosine decay fixes the length of the run before it starts: the learning rate at step ``t``
depends on the last step. WSD holds the rate flat and decays only at the end, linearly to
``final`` over the last ``decay`` fraction. A run stopped anywhere in the flat part can be
finished by a short decay, so one long run gives the end points of several shorter ones; this
is how a scaling sweep saves most of its compute (MiniCPM, DeepSeek), and nanochat's schedule
is a WSD with a long decay.

>>> round(wsd(500, 1000, warmup=10), 2), round(wsd(900, 1000, warmup=10), 2)
(1.0, 0.5)
>>> round(cosine(500, 1000, warmup=10), 2)
0.56
"""

from __future__ import annotations

import math


def cosine(step: int, steps: int, warmup: int, final: float = 0.1) -> float:
    """Linear warmup, then a cosine from 1 to ``final`` at the last step (chapter 07's)."""
    raise NotImplementedError


def wsd(step: int, steps: int, warmup: int, decay: float = 0.2, final: float = 0.0) -> float:
    """Linear warmup, flat at 1, then linear to ``final`` over the last ``decay`` of the steps."""
    raise NotImplementedError


def constant(step: int, steps: int, warmup: int) -> float:
    """Warmup, then flat: the stable phase of WSD without its decay."""
    raise NotImplementedError


SCHEDULES = {"cosine": cosine, "wsd": wsd, "constant": constant}


def factor(name: str, step: int, steps: int, warmup: int, decay: float = 0.2) -> float:
    raise NotImplementedError
