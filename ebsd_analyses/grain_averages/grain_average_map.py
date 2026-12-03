"""
Per-grain KAM and GND: the average KAM or GND density inside each grain.
Averaging over many points makes the value less sensitive to single noisy
points than the point-by-point maps.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.grain_averages.grain_average_map import grain_average_kam, grain_average_gnd, save_grain_average_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_grain_average_map(scan, "grain_KAM.png", quantity="kam")
    save_grain_average_map(scan, "grain_GND.png", quantity="gnd", structure="fcc")
    per_grain, as_map = grain_average_gnd(scan, structure="fcc")   # per_grain[k] = grain k + 1

WHAT IT CALCULATES
  The point-by-point KAM (ebsd_analyses/kam/kam_map.py) or GND (ebsd_analyses/gnd/gnd_map.py), averaged
  over the points of each grain (grains as in ebsd_analyses/grains/grain_map.py).

NOTES
  - Averaging reduces the scatter, but NOT the noise offset: if noise raises
    every point's KAM by the same amount, the grain average is raised too.
  - Grains with few points are less reliable; raise min_points to be strict.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.grain_math import get_grain_ids, per_grain_mean, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.gnd.gnd_map import gnd_map
from ebsd_analyses.kam.kam_map import kam_map


@journal_map("average KAM (°)", title="Grain-average KAM", low=0, result=1)
def grain_average_kam(scan, grain_ids=None, order=1, max_angle_deg=5.0, threshold_deg=DEFAULT_THRESHOLD_DEG,
                      min_points=DEFAULT_MIN_POINTS, phase=1):
    """Average KAM (deg) per grain: (per_grain, as_map)."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    return per_grain_mean(kam_map(scan, order, max_angle_deg, phase), ids)


@journal_map("average GND density (m$^{-2}$)", title="Grain-average GND density", log_scale=True, result=1)
def grain_average_gnd(scan, structure, grain_ids=None, order=1, max_angle_deg=5.0,
                      threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """Average GND density (m^-2) per grain: (per_grain, as_map). structure: "fcc" or "bcc"."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    return per_grain_mean(gnd_map(scan, structure, order, max_angle_deg, phase), ids)


def save_grain_average_map(scan, out_path, quantity="kam", structure=None, grain_ids=None, order=1,
                           max_angle_deg=5.0, threshold_deg=DEFAULT_THRESHOLD_DEG,
                           min_points=DEFAULT_MIN_POINTS, phase=1, title=None):
    """Save a map with every grain coloured by its average KAM (quantity="kam") or GND (quantity="gnd")."""
    if quantity == "kam":
        per_grain, as_map = grain_average_kam(scan, grain_ids, order, max_angle_deg, threshold_deg, min_points, phase)
        return save_value_map(as_map, scan, out_path, title or f"Grain-average KAM (order {order})",
                              "average KAM (°)", vmin=0, vmax=float(np.nanpercentile(per_grain, 95)))
    if quantity == "gnd":
        if structure is None:
            raise ValueError('For quantity="gnd", give structure="fcc" or "bcc".')
        per_grain, as_map = grain_average_gnd(scan, structure, grain_ids, order, max_angle_deg,
                                              threshold_deg, min_points, phase)
        positive = per_grain[np.isfinite(per_grain) & (per_grain > 0)]
        return save_value_map(np.where(as_map > 0, as_map, np.nan), scan, out_path,
                              title or f"Grain-average GND density from KAM (order {order})",
                              "average GND density (m$^{-2}$)", log_scale=True,
                              vmin=float(positive.min()), vmax=float(positive.max()))
    raise ValueError('quantity must be "kam" or "gnd".')
