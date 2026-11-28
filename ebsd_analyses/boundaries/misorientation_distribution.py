"""
Misorientation angle distribution: a histogram of the misorientation angles
across all boundaries between neighbouring points.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.boundaries.misorientation_distribution import (
        neighbour_misorientation_angles, save_misorientation_distribution)

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_misorientation_distribution(scan, "misorientation_distribution.png")
    angles = neighbour_misorientation_angles(scan)      # degrees, one per boundary segment

WHAT IT SHOWS
  Neighbouring-point ("correlated") misorientations above min_angle_deg (2 deg
  by default, below which differences are orientation noise). In fcc metals with
  annealing twins, a strong peak at 60 deg comes from Sigma-3 twin boundaries.
  For cubic crystals, angles cannot exceed 62.8 deg.

NOTES
  - The curve for randomly oriented grains (Mackenzie distribution) is not
    drawn yet; compare with it before calling a peak "texture".
"""

import matplotlib.pyplot as plt
import numpy as np

from ebsd_analyses.crystal.grain_math import neighbour_misorientations


def neighbour_misorientation_angles(scan, min_angle_deg=2.0, phase=1):
    """Misorientation angles (deg) of all neighbour pairs at or above min_angle_deg."""
    _, _, angles = neighbour_misorientations(scan, phase)
    angles = angles[np.isfinite(angles)]
    return angles[angles >= min_angle_deg]


def save_misorientation_distribution(scan, out_path, min_angle_deg=2.0, bin_width_deg=1.0, phase=1, title=None):
    """Save the histogram (fraction of boundary segments per bin)."""
    angles = neighbour_misorientation_angles(scan, min_angle_deg, phase)
    edges = np.arange(min_angle_deg, max(angles.max(), 63.0) + bin_width_deg, bin_width_deg)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(angles, bins=edges, weights=np.full(len(angles), 1 / len(angles)), color="tab:blue")
    ax.set(xlabel="misorientation angle (°)", ylabel="fraction of boundary segments",
           title=title or f"Misorientation angle distribution (neighbours, ≥ {min_angle_deg:g}°, n = {len(angles)})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
