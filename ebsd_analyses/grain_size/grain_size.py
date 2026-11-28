"""
Grain size: area and equivalent circle diameter (ECD) of every grain, and the
size distribution.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.grain_size.grain_size import grain_size_table, save_grain_size_histogram

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    table = grain_size_table(scan)                      # one row per grain
    print(table.describe())
    save_grain_size_histogram(scan, "grain_size.png", exclude_edge_grains=True)

WHAT IT CALCULATES
  area  = number of points in the grain x x_step x y_step   (µm²)
  ECD   = diameter of a circle with the same area = 2 * sqrt(area / pi)   (µm)
  touches_edge = True if the grain reaches the border of the map. Such grains
  are cut off by the map, so their true size is unknown; leave them out
  (exclude_edge_grains=True) for size statistics.
  The histogram shows both the number-weighted distribution (each grain counts
  once) and the area-weighted one (each grain counts by its area).

NOTES
  - Grains come from ebsd_analyses/grains/grain_map.py (15 deg limit, at least 10 points);
    Sigma-3 twins count as separate grains.
  - Grains of only a few points are poorly resolved; raise min_points to be strict.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ebsd_analyses.crystal.grain_math import get_grain_ids, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.crystal.orientation_math import step_size_um


def grain_size_table(scan, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                     min_points=DEFAULT_MIN_POINTS, phase=1):
    """One row per grain: grain, n_points, area_um2, ecd_um, touches_edge."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    n_grains = int(ids.max())
    x_step, y_step = step_size_um(scan)
    n_points = np.bincount(ids.ravel(), minlength=n_grains + 1)[1:]
    border = np.concatenate([ids[0, :], ids[-1, :], ids[:, 0], ids[:, -1]])
    touches = np.zeros(n_grains + 1, dtype=bool)
    touches[np.unique(border)] = True
    area = n_points * x_step * y_step
    return pd.DataFrame({
        "grain": np.arange(1, n_grains + 1),
        "n_points": n_points,
        "area_um2": area,
        "ecd_um": 2.0 * np.sqrt(area / np.pi),
        "touches_edge": touches[1:],
    })


def save_grain_size_histogram(scan, out_path, grain_ids=None, exclude_edge_grains=True, bins=30,
                              threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """Save number- and area-weighted ECD histograms side by side."""
    table = grain_size_table(scan, grain_ids, threshold_deg, min_points, phase)
    if exclude_edge_grains:
        table = table[~table["touches_edge"]]
    if table.empty:
        raise ValueError("No grains left (all touch the map edge?). Try exclude_edge_grains=False.")
    ecd, area = table["ecd_um"].to_numpy(), table["area_um2"].to_numpy()
    edges = np.linspace(0, ecd.max() * 1.02, bins + 1)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.hist(ecd, bins=edges, weights=np.full(len(ecd), 1 / len(ecd)), color="tab:blue")
    left.set(xlabel="ECD (µm)", ylabel="number fraction",
             title=f"Number-weighted: mean {ecd.mean():.3g} µm (n = {len(ecd)})")
    right.hist(ecd, bins=edges, weights=area / area.sum(), color="#c3121e")
    right.set(xlabel="ECD (µm)", ylabel="area fraction",
              title=f"Area-weighted: mean {np.average(ecd, weights=area):.3g} µm")
    note = "edge grains excluded" if exclude_edge_grains else "edge grains included"
    fig.suptitle(f"Grain size ({note}; Sigma-3 twins are separate grains)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
