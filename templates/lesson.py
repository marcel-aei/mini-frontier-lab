"""NN.M · Titel (5 Minuten, oder 30 bis 60 Minuten als Build-Session).

Was das Programm zeigt, in zwei Sätzen.

    uv run python akt-N-.../NN-slug/lessons/NN-slug.py

Läuft ohne Key im Sample-Modus. Für Build-Sessions: Ablauf im Video, ein Commit pro Schritt.

1. ...
2. ...
"""

from __future__ import annotations

from lab.core.config import get_settings


def main() -> None:
    settings = get_settings()
    print(f"Modus: {settings.mode.value}")


if __name__ == "__main__":
    main()
