"""
IPF maps: colour every point by which crystal direction points along a chosen
sample direction (X, Y or Z).

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.ipf.ipf_map import ipf_colors, save_ipf_map, save_ipf_key

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    save_ipf_map(scan, "IPF-Z.png", direction="z")     # also "x" or "y"
    save_ipf_key(scan, "IPF_key.png")                   # the colour triangle

    rgb = ipf_colors(scan, direction="z")               # the colours themselves, (rows, cols, 3)

COLOURS
  Red = <001>, green = <101>, blue = <111> along the chosen sample direction
  (for cubic crystals), using orix's IPFColorKeyTSL, the colour key of EDAX/TSL
  OIM. Points that are not indexed are black.

NOTES
  - Z is the sample normal; X and Y are the vendor's in-plane sample axes (the
    frame its Euler angles refer to). IPF-X and IPF-Y therefore depend on the
    vendor's axis convention; IPF-Z does not depend on the in-plane directions.
  - Colours follow the TSL key, so they can differ slightly from Bruker Esprit's
    own key in the middle of the triangle; the corners always agree.
  - Only one phase is coloured (phase=1 by default).
"""

import matplotlib.pyplot as plt
import numpy as np
from orix.plot import IPFColorKeyTSL
from orix.quaternion import Orientation
from orix.vector import Vector3d

from ebsd_analyses.crystal.figures import save_rgb_map, journal_map
from ebsd_analyses.crystal.orientation_math import map_shape, laue_group

SAMPLE_DIRECTIONS = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


@journal_map(title=lambda arguments: f"IPF-{arguments['direction'].upper()}")
def ipf_colors(scan, direction="z", phase=1):
    """RGB colour (0-1) of every point as an (n_rows, n_cols, 3) array; black = not indexed."""
    direction = direction.lower()
    if direction not in SAMPLE_DIRECTIONS:
        raise ValueError(f'direction must be "x", "y" or "z", not {direction!r}.')
    n_rows, n_cols = map_shape(scan)
    laue = laue_group(scan, phase)
    orientations = Orientation.from_euler(scan[["phi1", "PHI", "phi2"]].to_numpy(), symmetry=laue)
    key = IPFColorKeyTSL(laue, direction=Vector3d(SAMPLE_DIRECTIONS[direction]))
    rgb = key.orientation2color(orientations)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    rgb[~usable] = 0.0
    return rgb.reshape(n_rows, n_cols, 3)


def save_ipf_map(scan, out_path, direction="z", phase=1, title=None):
    """Save the IPF map of one sample direction as an image file."""
    rgb = ipf_colors(scan, direction, phase)
    return save_rgb_map(rgb, scan, out_path, title or f"IPF-{direction.upper()}")


def save_ipf_key(scan, out_path, phase=1):
    """Save the colour key (the IPF triangle) that explains the colours."""
    key = IPFColorKeyTSL(laue_group(scan, phase))
    fig = key.plot(return_figure=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
