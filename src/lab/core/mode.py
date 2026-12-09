"""Sample and live mode.

Every lesson that needs a frontier model runs in one of three modes:

* ``sample``: recorded responses from ``data/fixtures``. No key, no money, deterministic.
* ``live``: real API calls.
* ``record``: real API calls whose responses are saved as new fixtures.

The default is ``sample`` so CI and viewers can start without a key.
"""

from __future__ import annotations

import os
from enum import StrEnum


class Mode(StrEnum):
    SAMPLE = "sample"
    LIVE = "live"
    RECORD = "record"


def get_mode() -> Mode:
    raw = os.environ.get("EXTERNAL_MODE", Mode.SAMPLE.value).strip().lower()
    try:
        return Mode(raw)
    except ValueError as exc:
        allowed = ", ".join(m.value for m in Mode)
        raise ValueError(f"EXTERNAL_MODE={raw!r} is invalid, allowed: {allowed}") from exc
