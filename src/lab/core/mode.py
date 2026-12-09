"""Sample- und Live-Modus.

Jede Lektion, die ein Frontier-Modell braucht, läuft in drei Modi:

* ``sample``: aufgezeichnete Antworten aus ``data/fixtures``. Kein Key, kein Geld, deterministisch.
* ``live``: echte API-Aufrufe.
* ``record``: echte API-Aufrufe, deren Antworten als neue Fixtures gespeichert werden.

Standard ist ``sample``, damit CI und Zuschauer ohne Key starten können.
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
        raise ValueError(f"EXTERNAL_MODE={raw!r} ist ungültig, erlaubt: {allowed}") from exc
