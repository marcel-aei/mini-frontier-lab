"""Ein Plot-Stil für alle Lektionen: hell, ruhig, im Video gut lesbar.

Farben folgen festen Rollen und werden nie zyklisch vergeben. Die Reihenfolge der
Kategorienfarben ist farbenblind-geprüft (benachbarte Paare). Mehr als drei Serien in einem
Streudiagramm? Dann facettieren statt weitere Farben.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

CATEGORICAL = [
    "#257de0",  # blau
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # gelb
    "#ee7fac",  # magenta
    "#008a17",  # grün
    "#6a4ce2",  # violett
    "#ec4647",  # rot
]

# Feste Farbe pro Anbieter, damit Anthropic in jedem Plot dieselbe Farbe hat.
PROVIDER_COLORS = {
    "anthropic": CATEGORICAL[1],
    "openai": CATEGORICAL[2],
    "gemini": CATEGORICAL[0],
    "local": CATEGORICAL[6],
    "fake": TEXT_MUTED,
}

SEQUENTIAL = "Blues"


def set_style(font_scale: float = 1.0) -> None:
    """Setzt den Lab-Stil global. In jedem Notebook einmal oben aufrufen."""
    base = 12 * font_scale
    mpl.rcParams.update(
        {
            "figure.figsize": (8, 4.5),  # 16:9 passt ins Video
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlesize": base * 1.25,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": base,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 2.0,
            "lines.markersize": 7,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": base * 0.9,
            "ytick.labelsize": base * 0.9,
            "legend.frameon": False,
            "legend.fontsize": base * 0.9,
            "font.size": base,
            "text.color": TEXT,
        }
    )


def label_line_end(ax: plt.Axes, x, y, text: str, color: str, dx: float = 0.0) -> None:
    """Beschriftet eine Linie direkt an ihrem Ende statt mit Legende."""
    ax.annotate(
        text,
        xy=(x[-1], y[-1]),
        xytext=(6 + dx, 0),
        textcoords="offset points",
        va="center",
        color=TEXT,
        fontsize=mpl.rcParams["font.size"] * 0.9,
    )
    ax.plot([x[-1]], [y[-1]], "o", color=color, ms=6)


def caption(fig: plt.Figure, text: str) -> None:
    """Quelle oder Hinweis unten links, z. B. 'Preise: Stand 2026-12-09'. Ersetzt tight_layout."""
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=9, color=TEXT_MUTED)
