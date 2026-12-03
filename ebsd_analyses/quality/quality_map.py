"""
Quality maps: show how good the data is, point by point. Look at these before
trusting any other map.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf        # or: from ebsd_analyses.file_readers.ang import read_ang
    from ebsd_analyses.quality.quality_map import available_quality_columns, save_quality_map

    scan = read_bcf(DATA_DIR / "my_scan.bcf")
    print(available_quality_columns(scan))              # which ones this file has
    save_quality_map(scan, "pattern_quality", "PQ.png")
    save_quality_map(scan, "indexed", "indexed.png")
    iq = quality_values(scan, "IQ")                     # the numbers, (rows, cols); draws itself inside journal_style()

COLUMNS (which ones exist depends on the file format; see the reader's notes)
  Bruker .bcf:  pattern_quality (higher = sharper), mad (deg, lower = better), bands
  EDAX .ang:    IQ (higher = sharper), CI (0-1, higher = more certain), fit (deg, lower = better), SEM
  ASTAR PED (read with TEM_Analyses' read_ang): index (higher = better match, map maximum 100),
                reliability (0-1, higher = more certain; -1 = no solution)
  All:          phase (which material), indexed (True/False)
"""

import numpy as np

from ebsd_analyses.crystal.figures import save_value_map, save_category_map, journal_map
from ebsd_analyses.crystal.orientation_math import map_shape

_NUMERIC = {  # column: (colour map, label)
    "IQ": ("gray", "image quality (EDAX, a.u.)"),
    "pattern_quality": ("gray", "pattern quality (Bruker)"),
    "index": ("gray", "index (ASTAR, map maximum = 100)"),
    "CI": ("viridis", "confidence index"),
    "reliability": ("viridis", "reliability (ASTAR, 0-1)"),
    "mad": ("viridis_r", "MAD (°)"),
    "fit": ("viridis_r", "fit (°)"),
    "bands": ("viridis", "number of bands"),
    "SEM": ("gray", "SEM signal (a.u.)"),
}
_CATEGORY = ["phase", "indexed"]
_PHASE_COLOURS = ["tab:green", "tab:blue", "tab:purple", "tab:red", "tab:cyan"]


def available_quality_columns(scan):
    """The quality columns present in this scan."""
    return [c for c in list(_NUMERIC) + _CATEGORY if c in scan.columns]


def _label(arguments):
    return _NUMERIC.get(arguments["column"], ("viridis", arguments["column"]))[1]


def _colour_scheme(arguments):
    return _NUMERIC.get(arguments["column"], ("viridis", arguments["column"]))[0]


@journal_map(_label, title=lambda arguments: arguments["column"], cmap=_colour_scheme, low="p1", high="p99")
def quality_values(scan, column):
    """One quality column as a map of numbers, (n_rows, n_cols), e.g. quality_values(scan, "IQ")."""
    if column not in scan.columns:
        raise ValueError(f"{column!r} is not in this scan. Available: {available_quality_columns(scan)}")
    return scan[column].to_numpy(dtype=float).reshape(map_shape(scan))


def save_quality_map(scan, column, out_path, vmin=None, vmax=None, title=None):
    """Save a map of one quality column (default colour range: 1st-99th percentile)."""
    if column not in scan.columns:
        raise ValueError(f"{column!r} is not in this scan. Available: {available_quality_columns(scan)}")
    values = scan[column].to_numpy().reshape(map_shape(scan))

    if column == "indexed":
        return save_category_map(values.astype(int), ["0.15", "white"], ["not indexed", "indexed"],
                                 scan, out_path, title or "Indexed points")

    if column == "phase":
        phases = scan.attrs.get("phases", {})
        numbers = [int(p) for p in np.unique(values)]                 # e.g. [0, 1]
        names = ["none" if p == 0 else phases.get(p, {}).get("name", f"phase {p}") for p in numbers]
        colours = ["0.15" if p == 0 else _PHASE_COLOURS[(p - 1) % len(_PHASE_COLOURS)] for p in numbers]
        categories = np.searchsorted(numbers, values)               # 0, 1, ... in the order of `numbers`
        return save_category_map(categories, colours, names, scan, out_path, title or "Phase")

    cmap, label = _NUMERIC.get(column, ("viridis", column))
    values = values.astype(float)
    finite = values[np.isfinite(values)]
    vmin = vmin if vmin is not None else float(np.percentile(finite, 1))
    vmax = vmax if vmax is not None else float(np.percentile(finite, 99))
    return save_value_map(values, scan, out_path, title or label, label, cmap=cmap, vmin=vmin, vmax=vmax)
