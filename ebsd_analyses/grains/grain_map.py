"""
Grain map: split the scan into grains and colour each grain differently.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.grains.grain_map import grain_map, save_grain_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_grain_map(scan, "grains.png")
    grain_ids = grain_map(scan)                         # grain number of every point, (rows, cols)

    # Optional: pass grain_ids to grain_size, gos, grod, ... so they all use the same grains
    # and the segmentation is done only once.

WHAT IT CALCULATES
  A grain is a connected region of indexed points in which every neighbouring
  pair is misoriented by less than threshold_deg (15 deg by default, the usual
  high-angle boundary limit). Sigma-3 twins (60 deg) therefore count as separate
  grains. Regions smaller than min_points (10) are not counted as grains.
  Grain numbers are 1, 2, 3, ...; 0 = not in any grain (drawn grey).

NOTES
  - Twins as separate grains is the usual convention. For a grain size with
    twins merged into their parent grains, a different segmentation is needed
    (not included yet).
  - Orientation changes along a grain can add up beyond threshold_deg, even
    though every single step is smaller.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_rgb_map
from ebsd_analyses.crystal.grain_math import segment_grains, get_grain_ids, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS


def grain_map(scan, threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """Grain number of every point, (n_rows, n_cols): 1, 2, 3, ...; 0 = no grain."""
    return segment_grains(scan, threshold_deg, min_points, phase)


def save_grain_map(scan, out_path, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                   min_points=DEFAULT_MIN_POINTS, phase=1, title=None):
    """Save the grain map: every grain a random colour, points outside grains grey."""
    ids = get_grain_ids(scan, grain_ids, threshold_deg, min_points, phase)
    colours = np.random.default_rng(0).uniform(0.15, 0.95, size=(int(ids.max()) + 1, 3))
    colours[0] = 0.6                                   # no grain: grey
    return save_rgb_map(colours[ids], scan, out_path, title or f"Grains ({int(ids.max())} grains, {threshold_deg:g}° limit)")
