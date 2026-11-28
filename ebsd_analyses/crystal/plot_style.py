"""
Journal style for line plots, histograms and bar charts (not maps), shared by
the analysis packages. Internal.

    import matplotlib.pyplot as plt
    from ebsd_analyses.crystal.plot_style import journal_style, save_figure, FIGURE_SIZE, COLOURS, MARKERS

    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.plot(depth, kam, marker=MARKERS[0], color=COLOURS[0], markeredgecolor="black")
        save_figure(fig, "KAM_vs_depth.png")       # also writes KAM_vs_depth.tiff

The style: one 5 x 5 inch panel; Times New Roman, bold everywhere; a 1.5 pt
black frame; ticks pointing inward on all four sides with minor ticks (major
10 pt long, minor 5 pt); a framed legend; markers and bars with black edges.
Saved at 300 dpi as PNG and as LZW-compressed TIFF (lossless, accepted by
journals). The colour list has no orange.
"""

import logging
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt

FIGURE_SIZE = (5, 5)                      # inches, one panel
DPI = 300
# red, blue, green, purple, teal, olive, black, grey: one per scan / condition, in this order
COLOURS = ["#c3121e", "#0348a1", "#027608", "#7104b5", "#0193b0", "#949c01", "black", "0.5"]
MARKERS = ["o", "X", "s", "^", "D", "v", "P", "*"]

_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],     # fall back if Times is missing
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 16.5,
    "ytick.labelsize": 16.5,
    "legend.fontsize": 13,
    "mathtext.default": "bf",                 # bold symbols in labels such as m$^{-2}$
    "axes.linewidth": 1.5,
    "axes.edgecolor": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 10,
    "ytick.major.size": 10,
    "xtick.minor.size": 5,
    "ytick.minor.size": 5,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.minor.width": 1.0,
    "ytick.minor.width": 1.0,
    "legend.frameon": True,
    "legend.fancybox": True,
    "legend.edgecolor": "black",
    "lines.linewidth": 1.5,
    "lines.markersize": 9,
    "errorbar.capsize": 2,
}


@contextmanager
def journal_style():
    """Use the journal style for every figure made inside this 'with' block."""
    # with bold as the default weight, matplotlib reports every math font that has no bold
    # version ("findfont: Failed to find font weight bold ..."); harmless, so it is silenced here
    font_log = logging.getLogger("matplotlib.font_manager")
    level = font_log.level
    font_log.setLevel(logging.ERROR)
    try:
        with plt.rc_context(_STYLE):
            yield
    finally:
        font_log.setLevel(level)


def save_figure(fig, out_path, dpi=DPI):
    """Save fig as PNG (out_path) and as LZW-compressed TIFF with the same name; close it."""
    out_path = Path(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".tiff"), dpi=dpi, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return out_path.with_suffix(".png")
