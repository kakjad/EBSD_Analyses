"""
Grain shape: fit an ellipse to every grain and report its aspect ratio and the
direction it is elongated in.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.grain_shape.grain_shape import grain_shape_table, save_aspect_ratio_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    table = grain_shape_table(scan)                     # one row per grain
    save_aspect_ratio_map(scan, "aspect_ratio.png")

WHAT IT CALCULATES
  The ellipse with the same spread of points as the grain (from the second
  moments of the point positions):
    major_axis_um, minor_axis_um  full lengths of the ellipse axes
    aspect_ratio                  major / minor (1 = round)
    angle_deg                     direction of the major axis, 0-180 deg,
                                  measured counter-clockwise from the map's
                                  horizontal axis AS DRAWN on the map figures

NOTES
  - The angle refers to the map as displayed (columns to the right), not to
    a sample axis convention.
  - Grains with fewer than 10 points are not counted as grains; small grains
    still have pixel-shaped outlines, so their shapes are only rough.
"""

import numpy as np
import pandas as pd

from ebsd_analyses.crystal.figures import save_value_map
from ebsd_analyses.crystal.grain_math import get_grain_ids, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.crystal.orientation_math import step_size_um


def grain_shape_table(scan, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                      min_points=DEFAULT_MIN_POINTS, phase=1):
    """One row per grain: grain, n_points, major_axis_um, minor_axis_um, aspect_ratio, angle_deg."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    n_grains = int(ids.max())
    x_step, y_step = step_size_um(scan)
    rows, cols = np.indices(ids.shape)
    inside = ids > 0
    gid = ids[inside] - 1
    x = cols[inside] * x_step                     # to the right, as drawn
    y = -rows[inside] * y_step                    # upward, as drawn (rows run downward)

    def per_grain_sum(v):
        return np.bincount(gid, weights=v, minlength=n_grains)

    n = np.bincount(gid, minlength=n_grains).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = per_grain_sum(x) / n, per_grain_sum(y) / n
        dx, dy = x - mx[gid], y - my[gid]
        sxx, syy, sxy = per_grain_sum(dx * dx) / n, per_grain_sum(dy * dy) / n, per_grain_sum(dx * dy) / n
        # each point is a small square pixel, not a dot: add a square's own spread (side^2 / 12),
        # so a grain one pixel wide still has a finite width
        sxx, syy = sxx + x_step ** 2 / 12, syy + y_step ** 2 / 12
        half_sum, half_diff = (sxx + syy) / 2, np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
        lam_major, lam_minor = half_sum + half_diff, np.maximum(half_sum - half_diff, 0)
        major, minor = 4 * np.sqrt(lam_major), 4 * np.sqrt(lam_minor)   # full axes of the matching ellipse
        aspect = major / minor
    angle = np.degrees(0.5 * np.arctan2(2 * sxy, sxx - syy)) % 180
    return pd.DataFrame({
        "grain": np.arange(1, n_grains + 1),
        "n_points": n.astype(int),
        "major_axis_um": major,
        "minor_axis_um": minor,
        "aspect_ratio": aspect,
        "angle_deg": angle,
    })


def save_aspect_ratio_map(scan, out_path, grain_ids=None, vmax=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                          min_points=DEFAULT_MIN_POINTS, phase=1, title=None):
    """Save a map with every grain coloured by its aspect ratio."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    aspect = grain_shape_table(scan, ids).aspect_ratio.to_numpy()
    as_map = np.where(ids > 0, aspect[np.maximum(ids, 1) - 1], np.nan)
    vmax = vmax if vmax is not None else float(np.nanpercentile(aspect, 95))
    return save_value_map(as_map, scan, out_path, title or "Grain aspect ratio (ellipse fit)",
                          "aspect ratio (major / minor)", cmap="magma", vmin=1, vmax=vmax)
