"""
Saving map figures, shared by all analysis packages. Internal.

Every map is drawn in µm from the top-left corner of the scan (columns to the
right, rows downward), the way the microscope software displays it. Points
without a value (NaN) are drawn grey.

Optional overlays (boxes and lines in map rows/columns, curves in µm):
    boxes = [(row_start, row_stop, col_start, col_stop), ...]   drawn as white rectangles
    lines = [((row0, col0), (row1, col1)), ...]                 drawn as white lines
    curves = [(x_um, y_um), ...]                                drawn as red lines (e.g. a surface line)

JOURNAL MAPS: maps that draw themselves inside a journal_style() block
  The save_... functions above write a file straight away. The decorator
  journal_map() below is the other route: put it on the line above an analysis
  that returns one value per map point, and that analysis draws its own map,
  in the journal style, whenever it is called from a script inside
  "with journal_style(...):". The figure stays open so it can be checked;
  plot_style.save_all_figures() saves it. To make a new analysis do this:

      @journal_map("KAM (°)", title="KAM", low=0, high="p99")
      def kam_map(scan, order=1, ...):
          ...
          return kam            # (n_rows, n_cols); NaN = no value

  That one line is all the plotting an analysis needs.
"""

import functools
import inspect
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from ebsd_analyses.crystal.orientation_math import map_shape, step_size_um
from ebsd_analyses.crystal.plot_style import active_options

NO_DATA_GREY = "0.6"


def _new_map_axes(scan, width_inches=8.0):
    n_rows, n_cols = map_shape(scan)
    x_step, y_step = step_size_um(scan)
    width, height = n_cols * x_step, n_rows * y_step
    fig, ax = plt.subplots(figsize=(width_inches, width_inches * height / width + 0.8))
    ax.set_xlabel("distance (µm)")
    ax.set_ylabel("distance (µm)")
    return fig, ax, [0, width, height, 0]


def _draw_overlays(ax, scan, boxes, lines, curves=None):
    x_step, y_step = step_size_um(scan)
    for r0, r1, c0, c1 in boxes or []:
        ax.add_patch(matplotlib.patches.Rectangle((c0 * x_step, r0 * y_step), (c1 - c0) * x_step,
                                                  (r1 - r0) * y_step, fill=False, edgecolor="white", linewidth=1.5))
    for (r0, c0), (r1, c1) in lines or []:
        ax.plot([(c0 + 0.5) * x_step, (c1 + 0.5) * x_step], [(r0 + 0.5) * y_step, (r1 + 0.5) * y_step],
                color="white", linewidth=1.5)
        ax.plot([(c0 + 0.5) * x_step], [(r0 + 0.5) * y_step], "o", color="white", markersize=4)   # start
    for x_um, y_um in curves or []:
        ax.plot(x_um, y_um, color="#c3121e", linewidth=1.5)


def _finish(fig, ax, out_path, title, dpi):
    ax.set_title(title)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_value_map(values, scan, out_path, title, colorbar_label, cmap="viridis",
                   vmin=None, vmax=None, log_scale=False, boxes=None, lines=None, curves=None, dpi=300):
    """Save a map of one number per point (n_rows, n_cols) with a colour bar."""
    fig, ax, extent = _new_map_axes(scan)
    colormap = matplotlib.colormaps[cmap].copy()
    colormap.set_bad(NO_DATA_GREY)
    data = np.ma.masked_invalid(np.asarray(values, dtype=np.float64))
    if log_scale:
        image = ax.imshow(data, extent=extent, cmap=colormap, interpolation="nearest", norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        image = ax.imshow(data, extent=extent, cmap=colormap, interpolation="nearest", vmin=vmin, vmax=vmax)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).set_label(colorbar_label)
    _draw_overlays(ax, scan, boxes, lines, curves)
    return _finish(fig, ax, out_path, title, dpi)


def save_rgb_map(rgb, scan, out_path, title, boxes=None, lines=None, dpi=300):
    """Save a colour image (n_rows, n_cols, 3), values 0-1, e.g. an IPF map."""
    fig, ax, extent = _new_map_axes(scan)
    ax.imshow(np.clip(rgb, 0, 1), extent=extent, interpolation="nearest")
    _draw_overlays(ax, scan, boxes, lines)
    return _finish(fig, ax, out_path, title, dpi)


def save_category_map(categories, colors, labels, scan, out_path, title, background=None, dpi=300):
    """Save a map of categories (integers 0..k-1; -1 = no data/background) with a legend.

    background: optional (n_rows, n_cols, 3) image shown where the category is -1.
    """
    categories = np.asarray(categories)
    rgb = np.ones(categories.shape + (3,)) * matplotlib.colors.to_rgb(NO_DATA_GREY)
    if background is not None:
        rgb = np.array(background, dtype=float)
    for k, color in enumerate(colors):
        rgb[categories == k] = matplotlib.colors.to_rgb(color)
    fig, ax, extent = _new_map_axes(scan)
    ax.imshow(rgb, extent=extent, interpolation="nearest")
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in zip(colors, labels)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return _finish(fig, ax, out_path, title, dpi)


# ------------------------------------------------------------------------------
# Journal maps: an analysis draws its own map inside a journal_style() block
# ------------------------------------------------------------------------------
JOURNAL_MAP_WIDTH = 7.0          # inches, when journal_style() is given no figure_size


def _colour_limit(setting, values, positive_only=False):
    """One end of a colour scale: None = not set, a number = that number,
    "p99" = that percentile of the values in the map."""
    if setting is None or not isinstance(setting, str):
        return setting
    finite = values[np.isfinite(values) & (values > 0)] if positive_only else values[np.isfinite(values)]
    return float(np.percentile(finite, float(setting[1:]))) if finite.size else None


def draw_journal_map(values, scan, name, title, colorbar_label=None, cmap="viridis",
                     low=None, high=None, log_scale=False):
    """Draw one map in the journal style and leave the figure open (named `name`).

    values: (n_rows, n_cols), NaN = no value (drawn grey); or (n_rows, n_cols, 3)
    colours 0-1, drawn as they are with no colour bar. low / high: the ends of
    the colour scale, see journal_map(). Uses the options of the journal_style()
    block that is running (figure_size, ticks, colour_map). Returns the figure.
    """
    options = active_options() or {}
    n_rows, n_cols = map_shape(scan)
    x_step, y_step = step_size_um(scan)
    width, height = n_cols * x_step, n_rows * y_step
    figure_size = options.get("figure_size") or (JOURNAL_MAP_WIDTH, JOURNAL_MAP_WIDTH * height / width + 0.8)
    if plt.fignum_exists(name):          # the same call again replaces its figure
        plt.close(name)
    fig, ax = plt.subplots(figsize=figure_size, num=name)
    extent = [0, width, height, 0]
    values = np.asarray(values)
    if values.ndim == 3:
        ax.imshow(np.clip(values, 0, 1), extent=extent, interpolation="nearest")
    else:
        values = values.astype(np.float64)
        if log_scale:
            values = np.where(values > 0, values, np.nan)                 # a log scale cannot show 0
        vmin, vmax = _colour_limit(low, values, log_scale), _colour_limit(high, values, log_scale)
        colormap = matplotlib.colormaps[options.get("colour_map") or cmap].copy()
        colormap.set_bad(NO_DATA_GREY)
        data = np.ma.masked_invalid(values)
        scale = {"norm": LogNorm(vmin=vmin, vmax=vmax)} if log_scale else {"vmin": vmin, "vmax": vmax}
        image = ax.imshow(data, extent=extent, cmap=colormap, interpolation="nearest", **scale)
        # a pointed end on the colour bar wherever values lie beyond the colour scale
        below = vmin is not None and np.nanmin(values) < vmin
        above = vmax is not None and np.nanmax(values) > vmax
        extend = "both" if below and above else "min" if below else "max" if above else "neither"
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, extend=extend)
        if colorbar_label:
            bar.set_label(colorbar_label)
    ax.set_title(title)
    if options.get("ticks", True):
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


def journal_map(colorbar_label=None, title=None, cmap="viridis", low=None, high=None,
                log_scale=False, result=None):
    """Put "@journal_map(...)" on the line above an analysis so that it draws its
    own map inside a journal_style() block (see the top of this file).

      colorbar_label  text beside the colour bar, e.g. "KAM (°)"
      title           title of the map; default: the name of the function
      cmap            colour scheme (journal_style(colour_map=...) overrides it)
      low, high       ends of the colour scale: a number, or a percentile of the
                      map written "p1", "p99"; None = smallest / largest value
      log_scale       True for quantities spanning decades (GND density)
      result          for analyses that return several things: the position
                      (0, 1, ...) of the map among them

    colorbar_label, title and cmap may also be a function of the arguments
    the analysis was called with (a dict), for labels that depend on them.

    The analysis itself is unchanged: it returns what it always returned. The
    map is drawn only when the call comes from outside this package and a
    journal_style() block is running, so functions of the package that use
    one another, and scripts that do not use journal_style(), behave as before.
    """
    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def analysis_then_map(scan, *args, **kwargs):
            returned = function(scan, *args, **kwargs)
            called_from = sys._getframe(1).f_globals.get("__name__", "")
            if active_options() is None or called_from.startswith("ebsd_analyses"):
                return returned
            given = signature.bind(scan, *args, **kwargs).arguments          # what the caller wrote
            bound = signature.bind(scan, *args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)                                 # ... plus the defaults

            def choose(setting):
                return setting(arguments) if callable(setting) else setting

            # figure name = file name later: scan, analysis and the settings that were given
            settings = [f"{key}={value}" for key, value in list(given.items())[1:]
                        if isinstance(value, (str, int, float))]
            sample = Path(str(scan.attrs.get("source_file", ""))).stem
            name = " ".join(part for part in [sample, function.__name__, *settings] if part)
            draw_journal_map(returned if result is None else returned[result], scan, name,
                             choose(title) or function.__name__.replace("_", " "), choose(colorbar_label),
                             choose(cmap), low, high, log_scale)
            return returned
        return analysis_then_map
    return decorate
