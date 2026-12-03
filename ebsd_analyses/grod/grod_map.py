"""
GROD (grain reference orientation deviation): for every point, the
misorientation between that point and the mean orientation of its grain.
Shows how much each part of a grain is rotated away from the grain average.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.grod.grod_map import grod_map, save_grod_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_grod_map(scan, "GROD.png")
    grod = grod_map(scan)                               # degrees, (rows, cols); NaN outside grains

WHAT IT CALCULATES
  1. Grains as in ebsd_analyses/grains/grain_map.py (15 deg limit, at least 10 points).
  2. The mean orientation of each grain: every point is turned into its
     symmetric equivalent closest to the grain, then the orientations are
     averaged.
  3. GROD = misorientation angle (deg) between each point and its grain mean.

NOTES
  - The reference is the grain MEAN. For the deviation from a chosen point or
    region instead, see ebsd_analyses/lattice_rotation/rotation_angle_map.py.
  - Uses angles only, so it does not depend on the sample axis convention.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.grain_math import get_grain_ids, grain_mean_orientations, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.crystal.orientation_math import scan_matrices, symmetry_operators, disorientation_angles


@journal_map("GROD (°)", title="GROD", low=0, high="p99")
def grod_map(scan, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """GROD angle (deg) of every point, (n_rows, n_cols); NaN outside grains."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    mean = grain_mean_orientations(scan, ids, phase)
    flat = ids.ravel()
    inside = flat > 0
    out = np.full(flat.shape, np.nan)
    out[inside] = disorientation_angles(mean[flat[inside] - 1], scan_matrices(scan)[inside],
                                        symmetry_operators(scan, phase))
    return out.reshape(ids.shape)


def save_grod_map(scan, out_path, grain_ids=None, vmax_deg=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                  min_points=DEFAULT_MIN_POINTS, phase=1, title=None):
    """Save a GROD map (default colour scale top: 99th percentile)."""
    grod = grod_map(scan, grain_ids, threshold_deg, min_points, phase)
    vmax_deg = vmax_deg if vmax_deg is not None else float(np.nanpercentile(grod, 99))
    return save_value_map(grod, scan, out_path, title or "GROD (deviation from grain mean)",
                          "GROD (°)", cmap="inferno", vmin=0, vmax=vmax_deg)
