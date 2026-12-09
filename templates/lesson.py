"""NN.M · Title (5 minutes, or 30 to 60 minutes as a build session).

What the program shows, in two sentences.

    uv run python act-N-.../NN-slug/lessons/NN-slug.py

Runs without a key in sample mode. For build sessions: the plan for the video, one commit per step.

1. ...
2. ...
"""

from __future__ import annotations

from lab.core.config import get_settings


def main() -> None:
    settings = get_settings()
    print(f"Mode: {settings.mode.value}")


if __name__ == "__main__":
    main()
