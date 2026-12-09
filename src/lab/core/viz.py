"""One plot style for all lessons: light, calm, readable on screens and projectors.

Text uses Computer Modern, the LaTeX font, through matplotlib's built-in mathtext, so plots
match the formulas in the notebooks without needing a TeX installation. cmr10 lacks a few ASCII
glyphs (braces, angle brackets, straight quotes), so labels that show code or tokens use
``CODE_FONT`` instead.

Colors follow fixed roles and are never cycled. The order of the categorical colors is
colorblind-checked for adjacent pairs. More than three series in a scatter plot? Facet instead
of adding colors.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

CATEGORICAL = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]

# One fixed color per provider, so Anthropic has the same color in every plot.
PROVIDER_COLORS = {
    "anthropic": CATEGORICAL[1],
    "openai": CATEGORICAL[2],
    "gemini": CATEGORICAL[0],
    "local": CATEGORICAL[6],
    "fake": TEXT_MUTED,
}

SEQUENTIAL = "Blues"
CODE_FONT = "DejaVu Sans Mono"


def set_style(font_scale: float = 1.0) -> None:
    """Set the lab style globally. Call once at the top of every notebook."""
    base = 12 * font_scale
    mpl.rcParams.update(
        {
            "figure.figsize": (8, 4.5),  # 16:9
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlesize": base * 1.25,
            "axes.titleweight": "normal",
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
            # LaTeX look without a TeX installation: Computer Modern via mathtext.
            "font.family": "serif",
            "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,  # cmr10 has no Unicode minus sign
        }
    )


def label_line_end(ax: plt.Axes, x, y, text: str, color: str, dx: float = 0.0) -> None:
    """Label a line directly at its end instead of using a legend."""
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
    """Source or note at the bottom left, e.g. 'Prices as of 2026-12-09'. Replaces tight_layout."""
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=9, color=TEXT_MUTED)
