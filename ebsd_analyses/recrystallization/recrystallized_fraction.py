"""
Recrystallised fraction: call a grain "recrystallised" (or undeformed) if its
GOS is below a threshold, and report the area fraction of such grains.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.recrystallization.recrystallized_fraction import (
        classify_grains, recrystallized_fraction, save_recrystallization_map)

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    print(recrystallized_fraction(scan))                # area fraction, 0-1
    save_recrystallization_map(scan, "recrystallized.png")
    table = classify_grains(scan, gos_threshold_deg=1.5)

WHAT IT CALCULATES
  GOS per grain (see ebsd_analyses/gos/gos_map.py); recrystallised = GOS < gos_threshold_deg
  (2 deg by default). Fraction = recrystallised grain area / total grain area.

CHOOSE THE THRESHOLD WITH CARE
  Values of about 1-3 deg are used in the literature, and the right one depends
  on the material, the step size and the orientation noise of the set-up. Noisy
  data (e.g. TKD at small steps) raises every GOS a little. Check the GOS map
  first, and report the threshold you used with the result.
"""

import numpy as np
import pandas as pd

from ebsd_analyses.crystal.figures import save_category_map
from ebsd_analyses.crystal.grain_math import get_grain_ids, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.crystal.orientation_math import step_size_um
from ebsd_analyses.gos.gos_map import gos_values


def classify_grains(scan, gos_threshold_deg=2.0, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                    min_points=DEFAULT_MIN_POINTS, phase=1):
    """One row per grain: grain, gos_deg, area_um2, recrystallized (True/False)."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    per_grain, _ = gos_values(scan, ids, phase=phase)
    x_step, y_step = step_size_um(scan)
    n_points = np.bincount(ids.ravel(), minlength=int(ids.max()) + 1)[1:]
    return pd.DataFrame({
        "grain": np.arange(1, len(per_grain) + 1),
        "gos_deg": per_grain,
        "area_um2": n_points * x_step * y_step,
        "recrystallized": per_grain < gos_threshold_deg,
    })


def recrystallized_fraction(scan, gos_threshold_deg=2.0, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                            min_points=DEFAULT_MIN_POINTS, phase=1):
    """Area fraction (0-1) of grain area that is recrystallised."""
    table = classify_grains(scan, gos_threshold_deg, grain_ids, threshold_deg, min_points, phase)
    return float(table.loc[table.recrystallized, "area_um2"].sum() / table["area_um2"].sum())


def save_recrystallization_map(scan, out_path, gos_threshold_deg=2.0, grain_ids=None,
                               threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS,
                               phase=1, title=None):
    """Save a map: recrystallised grains blue, deformed grains red, no grain grey."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    table = classify_grains(scan, gos_threshold_deg, ids, phase=phase)
    recryst = table["recrystallized"].to_numpy()
    categories = np.where(ids > 0, np.where(recryst[np.maximum(ids, 1) - 1], 0, 1), -1)
    fraction = table.loc[table.recrystallized, "area_um2"].sum() / table["area_um2"].sum()
    return save_category_map(categories, ["tab:blue", "tab:red"],
                             [f"recrystallised (GOS < {gos_threshold_deg:g}°)", "deformed"], scan, out_path,
                             title or f"Recrystallised fraction {fraction:.1%} (GOS < {gos_threshold_deg:g}°)")
