"""
GAM (grain average misorientation): for every grain, the average misorientation
between neighbouring points INSIDE the grain. One number per grain; like a
grain-averaged KAM.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.gam.gam_map import gam_values, save_gam_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_gam_map(scan, "GAM.png")
    per_grain, as_map = gam_values(scan)                # per_grain[k] belongs to grain k + 1

WHAT IT CALCULATES
  All pairs of directly neighbouring points (left-right and up-down) that both
  belong to the same grain; GAM = the average of their misorientations.

NOTES
  - Grains as in ebsd_analyses/grains/grain_map.py (15 deg limit, at least 10 points), so all
    pairs used are below 15 deg.
  - Orientation noise adds to GAM, as for KAM.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.grain_math import get_grain_ids, neighbour_misorientations, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS


@journal_map("GAM (°)", title="GAM", low=0, high="p99", result=1)
def gam_values(scan, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """GAM (deg): (per_grain, as_map). per_grain[k] belongs to grain k + 1; as_map is NaN outside grains."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    flat = ids.ravel()
    n_grains = int(ids.max())
    a, b, angles = neighbour_misorientations(scan, phase)
    same = (flat[a] > 0) & (flat[a] == flat[b]) & np.isfinite(angles)
    gid = flat[a][same] - 1
    total = np.bincount(gid, weights=angles[same], minlength=n_grains)
    count = np.bincount(gid, minlength=n_grains)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_grain = np.where(count > 0, total / count, np.nan)
    as_map = np.where(ids > 0, per_grain[np.maximum(ids, 1) - 1], np.nan)
    return per_grain, as_map


def save_gam_map(scan, out_path, grain_ids=None, vmax_deg=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                 min_points=DEFAULT_MIN_POINTS, phase=1, title=None):
    """Save a map with every grain coloured by its GAM (default colour scale top: 95th percentile of grains)."""
    per_grain, as_map = gam_values(scan, grain_ids, threshold_deg, min_points, phase)
    vmax_deg = vmax_deg if vmax_deg is not None else float(np.nanpercentile(per_grain, 95))
    return save_value_map(as_map, scan, out_path, title or "GAM (grain average misorientation)",
                          "GAM (°)", cmap="plasma", vmin=0, vmax=vmax_deg)
