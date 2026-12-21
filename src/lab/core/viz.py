"""One plot style for all lessons: light, calm, readable on screens and projectors.

Text uses Computer Modern, the LaTeX font, through matplotlib's built-in mathtext, so plots
match the formulas in the notebooks without needing a TeX installation. cmr10 lacks a few ASCII
glyphs (braces, angle brackets, straight quotes), so labels that show code or tokens use
``CODE_FONT`` instead.

Colors follow fixed roles and are never cycled. The order of the categorical colors is
colorblind-checked for adjacent pairs. More than three series in a scatter plot? Facet instead
of adding colors.

Blue, orange and aqua mean Gemini, Anthropic and OpenAI wherever providers appear. A plot that
compares designs, strategies or variants next to providers takes its colors from ``VARIANTS``,
so that no color means two things in one lesson. ``reference``, ``better`` and ``log_ticks``
cover what a reader needs most often: the number to compare against, which way is good, and
tick labels that read as plain numbers.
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

# Series that are not providers (designs, strategies, variants), in this order. The first is a
# neutral dark grey for the baseline; the rest avoid the three provider colors.
VARIANTS = [
    "#4d4d4d",  # charcoal: the baseline or reference design
    "#6a4ce2",  # violet
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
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
            # A light box keeps a legend readable where it has to sit on data.
            "legend.frameon": True,
            "legend.framealpha": 0.85,
            "legend.facecolor": SURFACE,
            "legend.edgecolor": "none",
            "legend.fontsize": base * 0.85,
            "legend.borderaxespad": 0.3,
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


def reference(
    ax: plt.Axes, value: float, label: str, axis: str = "y", at: float | None = None, **kw
) -> None:
    """A dashed line at a value the reader should compare against, with a short label.

    ``at`` is where along the line the label sits, as a fraction of the axis (default: right
    end of a horizontal line, bottom of a vertical one). Above 0.5 the label is aligned to the
    left of that point, below 0.5 to the right.
    """
    style = {"color": TEXT_MUTED, "ls": "--", "lw": 1.2, "zorder": 1.5} | kw
    text = {"fontsize": mpl.rcParams["font.size"] * 0.8, "color": TEXT_MUTED}
    if axis == "y":
        at = 1.0 if at is None else at
        ax.axhline(value, **style)
        ax.annotate(
            label, xy=(at, value), xycoords=("axes fraction", "data"), xytext=(-2 if at > 0.5 else 2, 3),
            textcoords="offset points", ha="right" if at > 0.5 else "left", va="bottom", **text,
        )  # fmt: skip
    else:
        at = 0.0 if at is None else at
        ax.axvline(value, **style)
        ax.annotate(
            label, xy=(value, at), xycoords=("data", "axes fraction"), xytext=(3, 3 if at < 0.5 else -3),
            textcoords="offset points", ha="left", va="bottom" if at < 0.5 else "top", **text,
        )  # fmt: skip


def better(ax: plt.Axes, direction: str = "lower", axis: str = "y") -> None:
    """Add '(lower is better)' or '(higher is better)' to an axis label."""
    get, put = (ax.get_ylabel, ax.set_ylabel) if axis == "y" else (ax.get_xlabel, ax.set_xlabel)
    put(f"{get()} ({direction} is better)")


def log_ticks(axis, ticks, fmt="{:,g}") -> None:
    """Major ticks at the given values as plain numbers, no minor labels (``ax.xaxis``).

    ``fmt`` is a format string or a function of the value, e.g. ``lambda n: f"{n / 1e6:g}M"``.
    """
    from matplotlib.ticker import FixedLocator, NullFormatter

    axis.set_major_locator(FixedLocator(list(ticks)))
    axis.set_ticklabels([fmt(t) if callable(fmt) else fmt.format(t) for t in ticks])
    axis.set_minor_formatter(NullFormatter())


def sci(x: float) -> str:
    """A power of ten as it is printed in a paper: 3e17 becomes 3 x 10^17 in mathtext."""
    mantissa, exponent = f"{x:.0e}".split("e")
    power = f"10^{{{int(exponent)}}}"
    return f"${power}$" if mantissa == "1" else f"${mantissa} \\times {power}$"


def thousands(axis) -> None:
    """Tick labels with thousands separators, e.g. 400,000 (``ax.xaxis``)."""
    from matplotlib.ticker import FuncFormatter

    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def label_ends(
    ax: plt.Axes, x: float, ends: dict[str, float], colors=None, gap: float = 11, **kw
) -> None:
    """Label several line ends at ``x``, each in its line's color, moved apart where they touch.

    Call it after the axis limits are final: the spacing is computed in points on the page.
    """
    to_pt = 72 / ax.figure.dpi
    items = sorted(ends.items(), key=lambda kv: kv[1])
    ys = [ax.transData.transform((x, y))[1] * to_pt for _, y in items]
    placed: list[float] = []
    for y in ys:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    shift = (sum(ys) - sum(placed)) / len(ys)
    for (label, y), y0, y1 in zip(items, ys, placed):
        ax.annotate(
            label, (x, y), xytext=(6, y1 + shift - y0), textcoords="offset points", va="center",
            color=(colors or {}).get(label, TEXT), **{"fontsize": mpl.rcParams["font.size"] * 0.9} | kw,
        )  # fmt: skip
