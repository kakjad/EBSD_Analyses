"""
Boundary map: classify the boundary between every pair of neighbouring points
and draw the boundaries in colour.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.boundaries.boundary_map import boundary_fractions, save_boundary_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_boundary_map(scan, "boundaries.png")
    print(boundary_fractions(scan))                     # lengths and fractions; keys LAGB, HAGB, Sigma3, Sigma9

CATEGORIES (misorientation between two neighbouring points)
  below 2 deg            no boundary (orientation noise)
  2 to 15 deg            low-angle boundary (LAGB)          gold
  15 deg or more         high-angle boundary (HAGB)         black
     of which Sigma-3    60 deg about <111>, the annealing twin in fcc metals    red
     of which Sigma-9    38.9 deg about <110>                                     blue
  Sigma-3 and Sigma-9 are recognised with the Brandon criterion: the
  misorientation may deviate from the ideal one by at most 15 deg / sqrt(Sigma)
  (8.7 deg for Sigma-3, 5 deg for Sigma-9). Brandon, Acta Metall. 14 (1966) 1479.
  Sigma boundaries are only checked for cubic crystals.

LENGTHS
  Each neighbour pair is one boundary segment, one step long. boundary_fractions
  reports the total length of each category in µm, and fractions of the total.

NOTES
  - The boundary is drawn on both of its points, so lines are two points wide.
  - Uses misorientation angles and the crystal frame only, so it does not
    depend on the sample axis convention.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_category_map
from ebsd_analyses.crystal.grain_math import neighbour_misorientations
from ebsd_analyses.crystal.orientation_math import map_shape, scan_matrices, symmetry_operators, is_cubic, step_size_um

LOW_ANGLE_DEG = 2.0
HIGH_ANGLE_DEG = 15.0
CATEGORY_NAMES = ["LAGB", "HAGB", "Sigma3", "Sigma9"]                 # keys in boundary_fractions (plain text)
LEGEND_LABELS = ["LAGB (2-15°)", "HAGB (≥15°)", "Σ3 twin", "Σ9"]        # shown on the figure
CATEGORY_COLOURS = ["gold", "black", "red", "tab:blue"]
_CSL = {2: (3, 60.0, (1, 1, 1)), 3: (9, 38.94, (1, 1, 0))}    # category: (Sigma, angle, axis)


def _rotation_about(axis, angle_deg):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    t = np.radians(angle_deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def _deviation_from(M, ideal, sym):
    """Smallest angle (deg) between misorientations M (N, 3, 3) and an ideal one, over all
    symmetric equivalents on both sides."""
    S9 = sym.reshape(len(sym), 9)
    best = np.full(len(M), -np.inf)
    for s in sym:
        P = (M @ s) @ ideal.T
        best = np.maximum(best, (np.transpose(P, (0, 2, 1)).reshape(len(P), 9) @ S9.T).max(axis=1))
    return np.degrees(np.arccos(np.clip((best - 1) / 2, -1, 1)))


def classify_boundaries(scan, phase=1, low_angle_deg=LOW_ANGLE_DEG, sigma3_max_deviation_deg=None):
    """Category of every neighbour pair: (a, b, category). Flat point indices a, b;
    category 0 = LAGB, 1 = HAGB, 2 = Sigma-3, 3 = Sigma-9, -1 = no boundary.

    low_angle_deg: smallest misorientation counted as a boundary (default 2 deg).
    sigma3_max_deviation_deg: largest deviation from the ideal 60 deg <111> rotation
    still counted as Sigma-3; None = Brandon criterion (8.66 deg). Used by the
    sensitivity checks; normally leave both at their defaults."""
    a, b, angles = neighbour_misorientations(scan, phase)
    category = np.full(len(a), -1)
    finite = np.isfinite(angles)
    category[finite & (angles >= low_angle_deg) & (angles < HIGH_ANGLE_DEG)] = 0
    high = finite & (angles >= HIGH_ANGLE_DEG)
    category[high] = 1
    if is_cubic(scan, phase) and high.any():
        g = scan_matrices(scan)
        M = g[b[high]] @ np.transpose(g[a[high]], (0, 2, 1))
        sym = symmetry_operators(scan, phase)
        sub = category[high]
        for cat, (sigma, angle, axis) in _CSL.items():
            limit = 15.0 / np.sqrt(sigma)                                   # Brandon
            if sigma == 3 and sigma3_max_deviation_deg is not None:
                limit = sigma3_max_deviation_deg
            within = _deviation_from(M, _rotation_about(axis, angle), sym) <= limit
            sub[within & (sub == 1)] = cat
        category[high] = sub
    return a, b, category


def boundary_fractions(scan, phase=1):
    """Total length (µm) of each boundary category, and fractions of all boundaries and of HAGB."""
    n_rows, n_cols = map_shape(scan)
    a, b, category = classify_boundaries(scan, phase)
    x_step, y_step = step_size_um(scan)
    horizontal_pair = (b - a) == 1                       # left-right pair: shared edge is vertical
    seg = np.where(horizontal_pair, y_step, x_step)
    lengths = {name: float(seg[category == k].sum()) for k, name in enumerate(CATEGORY_NAMES)}
    total = sum(lengths.values())
    high = sum(lengths[n] for n in CATEGORY_NAMES[1:])
    return {
        "length_um": lengths,
        "fraction_of_all_boundaries": {n: v / total for n, v in lengths.items()} if total else {},
        "sigma3_fraction_of_HAGB": lengths["Sigma3"] / high if high else float("nan"),
    }


def save_boundary_map(scan, out_path, phase=1, title=None):
    """Save the boundary map, drawn over a grey image of the pattern quality (IQ)."""
    n_rows, n_cols = map_shape(scan)
    a, b, category = classify_boundaries(scan, phase)
    per_point = np.full(n_rows * n_cols, -1)
    for k in range(len(CATEGORY_NAMES)):                 # later categories are drawn on top
        per_point[a[category == k]] = k
        per_point[b[category == k]] = k

    quality_column = next((c for c in ("pattern_quality", "IQ") if c in scan.columns), None)
    background = None
    if quality_column:
        q = scan[quality_column].to_numpy().astype(float)
        lo, hi = np.nanpercentile(q, [1, 99])
        grey = np.clip((q - lo) / (hi - lo), 0, 1) * 0.6 + 0.35
        background = np.repeat(grey.reshape(n_rows, n_cols, 1), 3, axis=2)
    return save_category_map(per_point.reshape(n_rows, n_cols), CATEGORY_COLOURS, LEGEND_LABELS,
                             scan, out_path, title or "Grain boundaries", background=background)
