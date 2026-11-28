"""
Misorientation profile: how the orientation changes along a straight line
across the map.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.profiles.misorientation_profile import (
        misorientation_profile, save_misorientation_profile, save_profile_line_map)

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    start, end = (100, 50), (100, 400)                  # (row, column) of the two ends
    save_profile_line_map(scan, start, end, "profile_line.png")    # where the line is (on IPF-Z)
    save_misorientation_profile(scan, start, end, "profile.png")
    table = misorientation_profile(scan, start, end)    # the numbers, one row per point

  Rows count downward from the top of the map, columns to the right from the
  left edge, both starting at 0, as drawn on the map figures. To find the
  numbers, read them off a map figure (µm divided by the step size).

WHAT IT CALCULATES (along the line, point by point)
  point_to_point_deg    misorientation to the previous point on the line:
                        peaks mark boundaries
  point_to_origin_deg   misorientation to the first point on the line:
                        gradual rise = lattice rotation inside a grain
  Points that are not indexed get NaN.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ebsd_analyses.crystal.figures import save_rgb_map
from ebsd_analyses.crystal.orientation_math import map_shape, step_size_um, scan_matrices, symmetry_operators, disorientation_angles
from ebsd_analyses.ipf.ipf_map import ipf_colors


def _line_points(scan, start, end):
    n_rows, n_cols = map_shape(scan)
    (r0, c0), (r1, c1) = start, end
    for r, c in (start, end):
        if not (0 <= r < n_rows and 0 <= c < n_cols):
            raise ValueError(f"({r}, {c}) is outside the map ({n_rows} rows x {n_cols} columns).")
    n = max(abs(r1 - r0), abs(c1 - c0)) + 1
    rows = np.rint(np.linspace(r0, r1, n)).astype(int)
    cols = np.rint(np.linspace(c0, c1, n)).astype(int)
    return rows, cols


def misorientation_profile(scan, start, end, phase=1):
    """Table along the line: distance_um, row, col, point_to_point_deg, point_to_origin_deg."""
    rows, cols = _line_points(scan, start, end)
    n_rows, n_cols = map_shape(scan)
    x_step, y_step = step_size_um(scan)
    flat = rows * n_cols + cols
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()[flat]
    g = scan_matrices(scan)[flat]
    sym = symmetry_operators(scan, phase)

    p2p = np.full(len(flat), np.nan)
    pair_ok = usable[1:] & usable[:-1]
    p2p[1:][pair_ok] = disorientation_angles(g[:-1][pair_ok], g[1:][pair_ok], sym)

    p2o = np.full(len(flat), np.nan)
    if usable.any():
        origin = np.flatnonzero(usable)[0]
        p2o[usable] = disorientation_angles(np.repeat(g[origin][None], usable.sum(), axis=0), g[usable], sym)

    distance = np.hypot((rows - rows[0]) * y_step, (cols - cols[0]) * x_step)
    return pd.DataFrame({"distance_um": distance, "row": rows, "col": cols,
                         "point_to_point_deg": p2p, "point_to_origin_deg": p2o})


def save_misorientation_profile(scan, start, end, out_path, phase=1, title=None):
    """Save the two profiles (point-to-point and point-to-origin) as a figure."""
    table = misorientation_profile(scan, start, end, phase)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(table.distance_um, table.point_to_origin_deg, color="#c3121e", label="point to origin")
    ax.plot(table.distance_um, table.point_to_point_deg, color="tab:blue", label="point to point")
    ax.set(xlabel="distance along the line (µm)", ylabel="misorientation (°)",
           title=title or f"Misorientation profile from {tuple(start)} to {tuple(end)} (row, col)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_profile_line_map(scan, start, end, out_path, phase=1, title=None):
    """Save the IPF-Z map with the profile line drawn on it (dot = start)."""
    return save_rgb_map(ipf_colors(scan, "z", phase), scan, out_path,
                        title or "Profile line on IPF-Z (dot = start)", lines=[(tuple(start), tuple(end))])
