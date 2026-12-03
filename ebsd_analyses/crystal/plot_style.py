"""
Journal style for figures, shared by the analysis packages.

1. LINE PLOTS, HISTOGRAMS, BAR CHARTS (you draw them yourself)

    import matplotlib.pyplot as plt
    from ebsd_analyses.crystal.plot_style import journal_style, save_figure, FIGURE_SIZE, COLOURS, MARKERS

    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.plot(depth, kam, marker=MARKERS[0], color=COLOURS[0], markeredgecolor="black")
        save_figure(fig, "KAM_vs_depth.png")       # also writes KAM_vs_depth.tiff

2. MAPS (drawn for you): inside the block, calling a map analysis from your
   own script draws its map, with title, axis labels and colour bar chosen
   for that analysis. Look first, save when you are happy:

    import matplotlib.pyplot as plt
    from ebsd_analyses.crystal.plot_style import journal_style, save_all_figures
    from ebsd_analyses.kam.kam_map import kam_map
    from ebsd_analyses.gnd.gnd_map import gnd_map

    with journal_style(figure_size=(7, 5), font="Arial", font_size=14, ticks=True, colour_map="viridis"):
        kam_map(scan, order=3)                     # a figure appears for each call
        gnd_map(scan, "bcc", order=3)
    # save_all_figures("results")                  # remove the # once every figure looks right
    plt.show()

   Which analyses draw themselves, and with which labels, is set where each
   one is defined, by the line "@journal_map(...)" above it (see
   ebsd_analyses/crystal/figures.py). Calls made inside the package itself
   (e.g. gnd_map using kam_map) never draw.

The default style: Times New Roman, bold everywhere; a 1.5 pt black frame;
ticks pointing inward on all four sides with minor ticks (major 10 pt long,
minor 5 pt); a framed legend; markers and bars with black edges. Line plots
are one 5 x 5 inch panel. Saved at 300 dpi as PNG and as LZW-compressed TIFF
(lossless, accepted by journals). The colour list has no orange.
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


# The options of the journal_style() block that is running now (None outside any block).
# crystal/figures.py reads it to decide whether a map analysis should draw itself.
_active_options = None


def active_options():
    """The options of the journal_style() block that is running now, or None outside any block."""
    return _active_options


@contextmanager
def journal_style(figure_size=None, font=None, font_size=None, tick_font_size=None, ticks=True, colour_map=None):
    """Use the journal style for every figure made inside this 'with' block.

    With no arguments this is the default style described at the top of this
    file. Every argument is optional and changes one thing:

      figure_size     (width, height) in inches of the maps drawn for you.
                      Default: 7 inches wide, height from the shape of the map.
      font            font name, e.g. "Arial". Default: Times New Roman.
      font_size       size of titles, axis labels and colour-bar labels. Default 14.
      tick_font_size  size of the numbers along the axes. Default 16.5.
      ticks           False removes the tick marks and their numbers (and, on
                      maps, the axis labels that describe them). Default True.
      colour_map      colour scheme of the maps drawn for you, any matplotlib
                      name such as "viridis", "cividis", "gray". Default: the one
                      chosen for each analysis.

    Inside the block, a map analysis called from your own script draws its
    map (see the top of this file).
    """
    global _active_options
    style = dict(_STYLE)
    if font is not None:
        style["font.family"] = [font, "serif"]           # "serif" = the fall-back list above
    if font_size is not None:
        style.update({"font.size": font_size, "axes.labelsize": font_size,
                      "axes.titlesize": font_size, "legend.fontsize": font_size})
    if tick_font_size is not None:
        style.update({"xtick.labelsize": tick_font_size, "ytick.labelsize": tick_font_size})
    if not ticks:
        style.update({"xtick.bottom": False, "xtick.top": False, "ytick.left": False, "ytick.right": False,
                      "xtick.labelbottom": False, "ytick.labelleft": False,
                      "xtick.minor.visible": False, "ytick.minor.visible": False})

    # with bold as the default weight, matplotlib reports every math font that has no bold
    # version ("findfont: Failed to find font weight bold ..."); harmless, so it is silenced here
    font_log = logging.getLogger("matplotlib.font_manager")
    level = font_log.level
    font_log.setLevel(logging.ERROR)
    previous_options = _active_options
    _active_options = {"figure_size": figure_size, "ticks": ticks, "colour_map": colour_map}
    try:
        with plt.rc_context(style):
            yield
    finally:
        _active_options = previous_options
        font_log.setLevel(level)


def save_figure(fig, out_path, dpi=DPI):
    """Save fig as PNG (out_path) and as LZW-compressed TIFF with the same name; close it."""
    out_path = Path(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".tiff"), dpi=dpi, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return out_path.with_suffix(".png")


def save_all_figures(folder=".", dpi=DPI):
    """Save every figure that is open now, as PNG and TIFF, into `folder`; close them.

    Each file is named after its figure (the maps drawn inside journal_style()
    are named after the scan, the analysis and its settings). Call this once
    you have looked at the figures and are happy with them. Returns the PNG paths.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for number in plt.get_fignums():
        fig = plt.figure(number)
        name = fig.get_label() or f"figure_{number}"
        for character in '\\/:*?"<>|':                   # not allowed in Windows file names
            name = name.replace(character, "-")
        saved.append(save_figure(fig, folder / f"{name}.png", dpi))
    return saved
