"""
Lattice rotation angle: how far each point's lattice is rotated away from a
reference region that you choose (e.g. an undeformed area far from an indent,
notch or crack).

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.lattice_rotation.rotation_angle_map import rotation_angle_map, save_rotation_angle_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    rows, cols = (20, 60), (500, 600)                   # EXAMPLE box (rows 20-59, columns 500-599): choose
                                                        # one inside a single grain of YOUR map (see ebsd_analyses/grains/)
    save_rotation_angle_map(scan, rows, cols, "rotation_angle.png")
    angle = rotation_angle_map(scan, rows, cols)        # degrees, (rows, cols)

  Rows count downward from the top, columns to the right from the left edge,
  both starting at 0. (20, 60) means rows 20 up to but NOT including 60, as in
  Python slices. The box is drawn on the figure, so you can check it.

WHAT IT CALCULATES
  1. The mean orientation of the reference box (all indexed points inside it).
  2. For every point: the misorientation angle (deg) to that mean.
  Points rotated by more than max_angle_deg (15 deg) are taken to belong to
  other grains and get NaN (grey).

THE REFERENCE BOX MUST LIE INSIDE ONE GRAIN and be fairly undeformed: if its
points spread by more than 5 deg, the function stops with an error.

NOTES
  - This gives the rotation ANGLE only. The rotation about the sample x, y and
    z axes separately depends on the sample axis convention, which has not
    been checked yet (see file_readers notes), so it is not included.
  - With the grain mean as reference instead of a box, see ebsd_analyses/grod/grod_map.py.
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.grain_math import grain_mean_orientations
from ebsd_analyses.crystal.orientation_math import map_shape, scan_matrices, symmetry_operators, disorientation_angles

MAX_REFERENCE_SPREAD_DEG = 5.0


@journal_map("rotation angle (°)", title="Lattice rotation", low=0, high="p99")
def rotation_angle_map(scan, reference_rows, reference_cols, max_angle_deg=15.0, phase=1):
    """Rotation angle (deg) of every point relative to the reference box, (n_rows, n_cols)."""
    n_rows, n_cols = map_shape(scan)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy().reshape(n_rows, n_cols)
    box = np.zeros((n_rows, n_cols), dtype=np.int64)
    box[slice(*reference_rows), slice(*reference_cols)] = 1
    box[~usable] = 0
    if not box.any():
        raise ValueError("The reference box contains no indexed points.")

    reference = grain_mean_orientations(scan, box, phase)[0]
    g = scan_matrices(scan)
    sym = symmetry_operators(scan, phase)
    in_box = box.ravel() > 0
    spread = disorientation_angles(np.repeat(reference[None], in_box.sum(), axis=0), g[in_box], sym)
    if np.percentile(spread, 99) > MAX_REFERENCE_SPREAD_DEG:
        raise ValueError(f"The reference box spreads by {np.percentile(spread, 99):.1f} deg (99th percentile); "
                         "it probably covers more than one grain or a deformed region. Choose a smaller box.")

    flat_usable = usable.ravel()
    angle = np.full(n_rows * n_cols, np.nan)
    angle[flat_usable] = disorientation_angles(np.repeat(reference[None], flat_usable.sum(), axis=0),
                                               g[flat_usable], sym)
    angle[angle > max_angle_deg] = np.nan
    return angle.reshape(n_rows, n_cols)


def save_rotation_angle_map(scan, reference_rows, reference_cols, out_path, max_angle_deg=15.0,
                            vmax_deg=None, phase=1, title=None):
    """Save the rotation angle map with the reference box drawn in white."""
    angle = rotation_angle_map(scan, reference_rows, reference_cols, max_angle_deg, phase)
    vmax_deg = vmax_deg if vmax_deg is not None else float(np.nanpercentile(angle, 99))
    box = (reference_rows[0], reference_rows[1], reference_cols[0], reference_cols[1])
    return save_value_map(angle, scan, out_path, title or "Lattice rotation angle from the reference box",
                          "rotation angle (°)", cmap="inferno", vmin=0, vmax=vmax_deg, boxes=[box])
