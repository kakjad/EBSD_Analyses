"""
Depth below the sample surface for every point of a cross-section map. This
is the first step of every depth profile.

HOW TO USE (in main.py)

    from ebsd_analyses.file_readers.ang import read_ang               # or: from ebsd_analyses.file_readers.bruker_bcf import read_bcf
    from ebsd_analyses.depth_profiles.surface_depth import find_surface, save_surface_check_map

    scan = read_ang(DATA_DIR / "my_cross_section.ang")
    surface = find_surface(scan, surface_side="bottom")         # the mount is below the sample here
    save_surface_check_map(scan, surface, "surface_check.png")  # ALWAYS look at this first
    depth = surface["depth_um"]       # µm below the surface, (rows, cols); NaN outside the sample

WHAT IT DOES
  surface_side is the edge of the map (as displayed, row 0 at the top) on which
  the sample surface lies: "top", "bottom", "left" or "right".

  map_edge_is_surface=False (default): the map shows some mount (resin,
  plating, air) beyond the surface, and the surface is found in it.
    1. Sample or mount? The mount gives (almost) no diffraction pattern, so its
       pattern quality is near zero. A point counts as sample if its quality
       (IQ for .ang, pattern_quality for .bcf, index for ASTAR PED maps read
       with TEM_Analyses) is above sample_quality_fraction
       (default 0.05) of the typical sample quality (the median of the points
       above the Otsu threshold; Otsu, IEEE Trans. Syst. Man Cybern. 9 (1979) 62).
       Heavily deformed metal next to a peened or worn surface keeps a quarter
       to a half of the bulk quality even where it can no longer be indexed, so
       it still counts as sample. That is why the quality, not the indexed flag,
       is used. Only the largest connected piece of sample is kept, so
       particles lying detached in the mount are not taken for the surface.
    2. The surface line: in every column (every row for a left/right surface),
       coming from the mount side, the first point that starts a run of at
       least min_run sample points. Single bright specks in the mount (e.g.
       conductive particles) are therefore skipped. A column without such a
       run (a gap in the sample) takes the surface of its neighbours.
    3. The line is smoothed with a running median over smooth_points columns:
       spikes narrower than that are removed, wider features (dimples) stay.
    4. Depth of a point = its distance from the line along its column, times
       cos(tilt), where tilt is the angle of a straight line fitted through the
       surface line. For a flat but tilted surface this is the distance
       perpendicular to the surface. The surface lies at the outer edge of the
       first sample point, so that point's centre is half a step deep.

  map_edge_is_surface=True: the map edge on surface_side IS the surface (e.g. the
  scan started exactly at the edge, or the mount was cropped off). Every point
  counts as sample; depth = distance of its centre from that edge.

RETURNS a dictionary:
  depth_um          depth of every point (rows, cols); NaN outside the sample
  along_um          position of every point along the surface (rows, cols)
  sample            True where the point is sample (rows, cols)
  indexed           the scan's indexed flag as a map (rows, cols)
  surface_side, step_along_um, step_depth_um
  surface_along_um, surface_line_um   the surface line: its distance from the
                    surface-side map edge (µm) at each position along it
  tilt_deg          angle of the straight line fitted through the surface line
  surface_Rq_um, surface_Rt_um   rms and peak-to-valley height of the surface
                    line after removing that straight line (a rough guide only;
                    use a profilometer for real roughness values)
  settings          the settings used

NOTES / LIMITATIONS
  - Look at save_surface_check_map: the red line must follow the real surface.
    If it does not, change sample_quality_fraction, min_run or smooth_points.
  - Depth is measured along the map columns (rows). For a surface tilted by
    more than ~10 deg, or strongly curved, a warning is printed: crop or
    rotate the map so that the surface runs along one edge.
  - Pores or cracks inside the sample (mount-like points below the surface
    line) are left out (depth NaN), so they do not count as sample.
  - Uses point positions only, so it does not depend on the sample axis
    convention.
"""

import warnings

import numpy as np
from scipy.ndimage import label, median_filter

from ebsd_analyses.crystal.figures import save_value_map
from ebsd_analyses.crystal.orientation_math import map_shape, step_size_um

SIDES = ("top", "bottom", "left", "right")
QUALITY_COLUMNS = ("IQ", "pattern_quality", "index")   # .ang, .bcf, ASTAR PED (read with TEM_Analyses)


def _to_top(array, side):
    """Turn a map so that the surface side is the top edge (row 0)."""
    return {"top": lambda a: a, "bottom": lambda a: a[::-1], "left": lambda a: a.T,
            "right": lambda a: a.T[::-1]}[side](array)


def _from_top(array, side):
    """Undo _to_top."""
    return {"top": lambda a: a, "bottom": lambda a: a[::-1], "left": lambda a: a.T,
            "right": lambda a: a[::-1].T}[side](array)


def otsu_threshold(values):
    """Otsu threshold: the value that best splits a two-peaked histogram into two classes."""
    counts, edges = np.histogram(values, bins=256)
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(counts)
    w1 = w0[-1] - w0
    m0 = np.cumsum(counts * centres) / np.maximum(w0, 1)
    m1 = (np.sum(counts * centres) - np.cumsum(counts * centres)) / np.maximum(w1, 1)
    return float(centres[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def sample_mask(scan, quality_column=None, sample_quality_fraction=0.05):
    """True where a point is sample (not mount), as an (n_rows, n_cols) map.

    Returns (mask, quality_column, quality_limit)."""
    n_rows, n_cols = map_shape(scan)
    column = quality_column or next((c for c in QUALITY_COLUMNS if c in scan.columns), None)
    if column is None:
        raise ValueError(f"No pattern-quality column ({', '.join(QUALITY_COLUMNS)}) in the scan; "
                         "pass quality_column=..., or use map_edge_is_surface=True.")
    q = scan[column].to_numpy(dtype=np.float64).reshape(n_rows, n_cols)
    finite = np.isfinite(q)
    clearly_sample = finite & (q > otsu_threshold(q[finite]))
    limit = sample_quality_fraction * float(np.median(q[clearly_sample]))
    return finite & (q > limit), column, limit


def find_surface(scan, surface_side, map_edge_is_surface=False, quality_column=None,
                 sample_quality_fraction=0.05, min_run=5, smooth_points=21):
    """Find the surface and the depth of every point; see the top of this file."""
    if surface_side not in SIDES:
        raise ValueError(f"surface_side must be one of {SIDES}, not {surface_side!r}.")
    n_rows, n_cols = map_shape(scan)
    x_step, y_step = step_size_um(scan)
    step_depth, step_along = (y_step, x_step) if surface_side in ("top", "bottom") else (x_step, y_step)
    indexed = scan["indexed"].to_numpy().reshape(n_rows, n_cols)
    settings = dict(surface_side=surface_side, map_edge_is_surface=map_edge_is_surface)

    if not map_edge_is_surface:
        sample, column, limit = sample_mask(scan, quality_column, sample_quality_fraction)
        # keep only the largest connected piece of sample: detached particles in the mount are dropped
        pieces, n_pieces = label(sample)
        if n_pieces > 1:
            sample = pieces == (np.argmax(np.bincount(pieces.ravel())[1:]) + 1)
        settings.update(quality_column=column, quality_limit=limit,
                        sample_quality_fraction=sample_quality_fraction, min_run=min_run,
                        smooth_points=smooth_points)
        turned = _to_top(sample, surface_side)                       # (depth, along)
        n_depth, n_along = turned.shape
        if min_run > n_depth:
            raise ValueError(f"min_run ({min_run}) is larger than the map ({n_depth} points deep).")
        # run[r, c]: points r .. r + min_run - 1 of column c are all sample
        run = np.lib.stride_tricks.sliding_window_view(turned, min_run, axis=0).all(axis=-1)
        has_run = run.any(axis=0)
        if not has_run.any():
            raise ValueError(f"No run of {min_run} sample points found from the {surface_side} side. "
                             "Check surface_side and the surface check map.")
        first = run.argmax(axis=0).astype(np.float64)
        # columns without such a run (a gap in the sample, or the padded edge column of a hexagonal
        # grid) take the surface position of their neighbours
        columns = np.arange(n_along)
        first = np.interp(columns, columns[has_run], first[has_run])
        surface_rows = median_filter(first, size=smooth_points, mode="nearest")
        if np.mean(surface_rows == 0) > 0.9:
            warnings.warn(f"No mount found on the {surface_side} side: the surface line is the map "
                          "edge almost everywhere. Check surface_side, or use map_edge_is_surface=True.")
    else:
        sample = np.ones((n_rows, n_cols), dtype=bool)
        turned = _to_top(sample, surface_side)
        n_depth, n_along = turned.shape
        has_run = np.ones(n_along, dtype=bool)
        surface_rows = np.zeros(n_along)

    surface_um = surface_rows * step_depth
    along = (np.arange(n_along) + 0.5) * step_along
    tilt_deg, rq, rt = 0.0, np.nan, np.nan
    if not map_edge_is_surface and has_run.sum() > 10:
        slope, offset = np.polyfit(along[has_run], surface_um[has_run], 1)
        tilt_deg = float(np.degrees(np.arctan(slope)))
        residual = surface_um[has_run] - (slope * along[has_run] + offset)
        rq, rt = float(np.sqrt(np.mean(residual ** 2))), float(np.ptp(residual))
        if abs(tilt_deg) > 10:
            warnings.warn(f"The surface is tilted by {tilt_deg:.1f} deg from the map edge; depths are "
                          "measured along the columns, so crop or rotate the map for a better result.")

    centre_um = (np.arange(n_depth) + 0.5) * step_depth
    depth = (centre_um[:, None] - surface_um[None, :]) * np.cos(np.radians(tilt_deg))
    depth[(depth < 0) | ~turned] = np.nan

    return {
        "depth_um": _from_top(depth, surface_side),
        "along_um": _from_top(np.broadcast_to(along, (n_depth, n_along)).copy(), surface_side),
        "sample": sample,
        "indexed": indexed,
        "surface_side": surface_side,
        "step_along_um": step_along,
        "step_depth_um": step_depth,
        "surface_along_um": along,
        "surface_line_um": surface_um,
        "tilt_deg": tilt_deg,
        "surface_Rq_um": rq,
        "surface_Rt_um": rt,
        "settings": settings,
    }


def save_surface_check_map(scan, surface, out_path, title=None):
    """Save the pattern-quality map with the surface line drawn in red, to check it by eye."""
    n_rows, n_cols = map_shape(scan)
    x_step, y_step = step_size_um(scan)
    column = surface["settings"].get("quality_column") or next(
        (c for c in QUALITY_COLUMNS if c in scan.columns), None)
    if column is not None:
        values, label = scan[column].to_numpy(dtype=np.float64).reshape(n_rows, n_cols), column
    else:
        values, label = surface["depth_um"], "depth (µm)"
    along, line = surface["surface_along_um"], surface["surface_line_um"]
    side = surface["surface_side"]
    width, height = n_cols * x_step, n_rows * y_step
    x, y = {"top": (along, line), "bottom": (along, height - line),
            "left": (line, along), "right": (width - line, along)}[side]
    lo, hi = np.nanpercentile(values, [1, 99])
    return save_value_map(values, scan, out_path,
                          title or f"Surface line (red), tilt {surface['tilt_deg']:.1f}°",
                          label, cmap="gray", vmin=lo, vmax=hi, curves=[(x, y)])


def save_depth_map(scan, surface, out_path, title=None):
    """Save a map of the depth below the surface (grey = outside the sample)."""
    return save_value_map(surface["depth_um"], scan, out_path, title or "Depth below the surface",
                          "depth (µm)", cmap="viridis")
