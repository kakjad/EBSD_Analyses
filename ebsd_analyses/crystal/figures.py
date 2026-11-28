"""
Saving map figures, shared by all analysis packages. Internal.

Every map is drawn in µm from the top-left corner of the scan (columns to the
right, rows downward), the way the microscope software displays it. Points
without a value (NaN) are drawn grey.

Optional overlays (boxes and lines in map rows/columns, curves in µm):
    boxes = [(row_start, row_stop, col_start, col_stop), ...]   drawn as white rectangles
    lines = [((row0, col0), (row1, col1)), ...]                 drawn as white lines
    curves = [(x_um, y_um), ...]                                drawn as red lines (e.g. a surface line)
"""

import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from ebsd_analyses.crystal.orientation_math import map_shape, step_size_um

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
