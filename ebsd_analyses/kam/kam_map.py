"""
KAM (kernel average misorientation): for every point, the average misorientation
to its neighbours. A measure of local lattice curvature, i.e. local deformation.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.kam.kam_map import kam_map, save_kam_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_kam_map(scan, "KAM.png")                       # 1st neighbours, 5 deg limit
    kam = kam_map(scan, order=3)                        # the values (deg), (rows, cols)

WHAT IT CALCULATES
  For each point: the misorientations to the 4 points `order` steps away
  (left, right, up, down) are averaged, leaving out pairs above max_angle_deg
  (5 deg by default) so that grain and twin boundaries are not counted as
  curvature. Points that are not indexed, or have no valid neighbour pair, get
  NaN (drawn grey). See e.g. Wright, Nowell & Field, Microsc. Microanal. 17
  (2011) 316 for KAM and its use.

NOTES
  - Orientation noise adds to KAM everywhere: an undeformed crystal does not
    give 0. Compare regions and scans measured the same way, not absolute values
    from different set-ups. A larger `order` reduces the noise share.
  - KAM uses only misorientation angles, so it does not depend on the sample
    axis convention.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.orientation_math import map_shape, scan_matrices, symmetry_operators, disorientation_angles


@journal_map("KAM (°)", title="KAM", low=0, high="p99")
def kam_map(scan, order=1, max_angle_deg=5.0, phase=1):
    """KAM in degrees for every point, as an (n_rows, n_cols) array (NaN = no value)."""
    n_rows, n_cols = map_shape(scan)
    g = scan_matrices(scan).reshape(n_rows, n_cols, 3, 3)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy().reshape(n_rows, n_cols)
    sym = symmetry_operators(scan, phase)
    n = order

    total = np.zeros((n_rows, n_cols))
    count = np.zeros((n_rows, n_cols))
    neighbour_pairs = [
        ((slice(None), slice(0, -n)), (slice(None), slice(n, None))),   # point and the point n columns to its right
        ((slice(0, -n), slice(None)), (slice(n, None), slice(None))),   # point and the point n rows below it
    ]
    for here, there in neighbour_pairs:
        both = usable[here] & usable[there]
        angles = np.full(both.shape, np.nan)
        angles[both] = disorientation_angles(g[here][both], g[there][both], sym)
        keep = both & (angles <= max_angle_deg)
        for side in (here, there):            # each pair counts for both of its points
            total[side] += np.where(keep, angles, 0.0)
            count[side] += keep

    with np.errstate(invalid="ignore", divide="ignore"):
        kam = np.where(count > 0, total / count, np.nan)
    kam[~usable] = np.nan
    return kam


def save_kam_map(scan, out_path, order=1, max_angle_deg=5.0, phase=1, vmax_deg=None, title=None):
    """Save a KAM map. vmax_deg sets the top of the colour scale (default: 99th percentile)."""
    kam = kam_map(scan, order, max_angle_deg, phase)
    if vmax_deg is None:
        vmax_deg = float(np.nanpercentile(kam, 99))
    return save_value_map(kam, scan, out_path, title or f"KAM (neighbour order {order})",
                          "KAM (°)", vmin=0, vmax=vmax_deg)
