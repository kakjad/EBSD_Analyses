"""
GND density estimated from KAM: rho_GND = 2 * theta / (b * u).

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.gnd.gnd_map import gnd_map, save_gnd_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_gnd_map(scan, "GND.png", structure="fcc")     # "fcc" (Cu, Ni, Al) or "bcc" (W, Fe)
    gnd = gnd_map(scan, structure="fcc", order=3)      # the values (m^-2), (rows, cols)

WHAT IT CALCULATES
  theta = KAM in radians (see ebsd_analyses/kam/kam_map.py), u = the mean distance to the
  kernel points (order * step size on a square grid; see kernel_distance_um
  in ebsd_analyses/crystal/orientation_math.py for hexagonal grids), b = Burgers vector from the lattice parameter
  in scan.attrs["phases"] (fcc: a/sqrt(2), bcc: a*sqrt(3)/2). This is the
  relation of Kubin & Mortensen, Scripta Mater. 48 (2003) 119, as used for
  EBSD KAM maps by Calcagnotto et al., Mater. Sci. Eng. A 527 (2010) 2738.

YOU MUST CHOOSE `structure`: the file only says "cubic", not fcc or bcc.

NOTES / LIMITATIONS
  - A lower-bound estimate: it only sees the misorientation that survives the
    KAM boundary limit, and only in the plane of the map.
  - Orientation noise gives a non-zero GND everywhere, and its share grows as
    1/u: at small steps and order 1 the noise can dominate. Use a larger
    `order`, and compare like with like, not absolute values across set-ups.
  - Uses misorientation angles only, so it does not depend on the sample axis
    convention. (A Nye-tensor GND, which does, is not included yet.)
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, journal_map
from ebsd_analyses.crystal.orientation_math import burgers_vector_m, kernel_distance_um
from ebsd_analyses.kam.kam_map import kam_map


@journal_map("GND density (m$^{-2}$)", title="GND density", low="p1", high="p99", log_scale=True)
def gnd_map(scan, structure, order=1, max_angle_deg=5.0, phase=1):
    """GND density (m^-2) for every point as an (n_rows, n_cols) array (NaN = no value)."""
    lattice_a = scan.attrs["phases"][phase]["lattice_constants"][0]       # Angstrom
    b = burgers_vector_m(lattice_a, structure)
    u = kernel_distance_um(scan, order) * 1e-6                            # metres
    kam_deg = kam_map(scan, order, max_angle_deg, phase)
    return 2.0 * np.radians(kam_deg) / (b * u)


def save_gnd_map(scan, out_path, structure, order=1, max_angle_deg=5.0, phase=1,
                 vmin=None, vmax=None, title=None):
    """Save a GND density map on a logarithmic colour scale (default range: 1st-99th percentile)."""
    gnd = gnd_map(scan, structure, order, max_angle_deg, phase)
    positive = gnd[np.isfinite(gnd) & (gnd > 0)]
    vmin = vmin if vmin is not None else float(np.percentile(positive, 1))
    vmax = vmax if vmax is not None else float(np.percentile(positive, 99))
    shown = np.where(gnd > 0, gnd, np.nan)                                # log scale cannot show 0
    return save_value_map(shown, scan, out_path, title or f"GND density from KAM (order {order})",
                          "GND density (m$^{-2}$)", vmin=vmin, vmax=vmax, log_scale=True)
