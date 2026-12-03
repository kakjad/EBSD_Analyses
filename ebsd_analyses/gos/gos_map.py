"""
GOS (grain orientation spread): for every grain, the average misorientation
between its points and the grain's mean orientation, i.e. the average GROD of
the grain. One number per grain: low GOS = undeformed, high GOS = deformed.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.gos.gos_map import gos_values, save_gos_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_gos_map(scan, "GOS.png")
    per_grain, as_map = gos_values(scan)                # per_grain[k] belongs to grain k + 1

NOTES
  - Grains as in ebsd_analyses/grains/grain_map.py (15 deg limit, at least 10 points).
  - Used to separate recrystallised from deformed grains:
    see ebsd_analyses/recrystallization/recrystallized_fraction.py.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.grain_math import get_grain_ids, per_grain_mean, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.grod.grod_map import grod_map


@journal_map("GOS (°)", title="GOS", low=0, high="p99", result=1)
def gos_values(scan, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """GOS (deg): (per_grain, as_map). per_grain[k] belongs to grain k + 1; as_map is NaN outside grains."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    return per_grain_mean(grod_map(scan, ids, phase=phase), ids)


def save_gos_map(scan, out_path, grain_ids=None, vmax_deg=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                 min_points=DEFAULT_MIN_POINTS, phase=1, title=None):
    """Save a map with every grain coloured by its GOS (default colour scale top: 95th percentile of grains)."""
    per_grain, as_map = gos_values(scan, grain_ids, threshold_deg, min_points, phase)
    vmax_deg = vmax_deg if vmax_deg is not None else float(np.nanpercentile(per_grain, 95))
    return save_value_map(as_map, scan, out_path, title or "GOS (grain orientation spread)",
                          "GOS (°)", cmap="plasma", vmin=0, vmax=vmax_deg)
