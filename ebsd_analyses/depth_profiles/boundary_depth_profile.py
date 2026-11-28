"""
Grain boundaries in depth bands below the surface: how much low-angle (LAGB),
high-angle (HAGB) and Sigma-3 twin boundary there is at each depth, the
Sigma-3 share, and the mean grain size measured along lines parallel to the
surface.

HOW TO USE (in main.py)

    from ebsd_analyses.depth_profiles.surface_depth import find_surface
    from ebsd_analyses.depth_profiles.boundary_depth_profile import boundary_depth_table
    from ebsd_analyses.depth_profiles.value_depth_profile import save_depth_profile_plot

    surface = find_surface(scan, surface_side="bottom")
    table = boundary_depth_table(scan, surface, band_um=20, bulk_depth_um=(400, 600))
    table.to_csv("boundaries_vs_depth.csv", index=False)
    save_depth_profile_plot(table, "sigma3_fraction_of_HAGB", "sigma3_vs_depth.png",
                            ylabel="Σ3 fraction of HAGB length")

WHAT IT CALCULATES (one row per depth band)
  Boundaries are classified exactly as in ebsd_analyses/boundaries/boundary_map.py: LAGB
  2-15 deg, HAGB 15 deg or more, Sigma-3 and Sigma-9 by the Brandon criterion.
  Every neighbour pair of indexed points across a boundary is one boundary
  segment, one step long, placed at the mean depth of its two points.
  n_pairs              neighbour pairs of indexed points in the band
  indexed_area_um2     area of the indexed sample points in the band
  LAGB_per_um, HAGB_per_um, Sigma3_per_um
                       boundary length per unit area (µm per µm², i.e. 1/µm);
                       HAGB here leaves out Sigma-3 (Sigma-9 is included)
  sigma3_fraction_of_HAGB   Sigma-3 length / (Sigma-3 + other HAGB length).
                       Unlike the lengths per area it does not depend on how
                       many boundaries the sample has overall, so it is the
                       better number for comparing different samples.
  intercept_um         mean linear intercept along lines parallel to the
                       surface: line length / number of HAGB crossings, Sigma-3
                       counted as a boundary (the lineal intercept method of
                       ASTM E112)
  intercept_no_twins_um     the same with Sigma-3 not counted, i.e. the grain
                       size when twins are not taken as grain boundaries.
                       NaN where a band has no crossing (e.g. a single crystal),
                       and no interval when grains are so coarse that resampled
                       strips often contain no crossing.
  each with _ci_low / _ci_high (95 %, spatial block bootstrap, exactly as in
  value_depth_profile.py) and, with bulk_depth_um, _bulk, _excess and
  _excess_ci_low / _excess_ci_high.

ignore_isolated_points=True leaves out every pair that involves an isolated
  point: an indexed point with at least two indexed neighbours, none of them
  within isolated_limit_deg (default 5 deg). Such points are usually misindexed
  patterns; they are common next to a deformed surface and fake boundaries of
  every type. Compare both settings when a near-surface result matters.

NOTES / LIMITATIONS
  - On a square grid a boundary is counted as a staircase of point edges, so
    an inclined boundary is on average ~1.27 times (4/pi) longer than it
    really is. The bias is the same at every depth and in every scan with the
    same step, and cancels in sigma3_fraction_of_HAGB.
  - Twins thinner than about two steps are not resolved: a low Sigma-3 value
    can mean twins too thin to see, not no twins.
  - Pairs need both points indexed, so an unindexed surface layer has few
    pairs (see n_pairs); bands with fewer than min_pairs pairs get NaN.
  - Uses misorientation angles and point positions only, so it does not
    depend on the sample axis convention.
"""

import numpy as np
import pandas as pd

from ebsd_analyses.boundaries.boundary_map import classify_boundaries, LOW_ANGLE_DEG
from ebsd_analyses.crystal.grain_math import neighbour_misorientations
from ebsd_analyses.crystal.orientation_math import map_shape, step_size_um
from ebsd_analyses.depth_profiles.value_depth_profile import (
    bands_and_strips, bootstrap_weights, add_ratio_columns)

LAGB, HAGB, SIGMA3, SIGMA9 = 0, 1, 2, 3          # categories from classify_boundaries


def boundary_pairs(scan, surface=None, phase=1, low_angle_deg=LOW_ANGLE_DEG, sigma3_max_deviation_deg=None,
                   ignore_isolated_points=False, isolated_limit_deg=5.0):
    """Every neighbour pair of indexed points, one row each: point_a, point_b (flat indices),
    category (-1 none, 0 LAGB, 1 HAGB, 2 Sigma-3, 3 Sigma-9), length_um (the shared point edge),
    horizontal (left-right pair), and, with a surface, depth_um and along_um of the pair's middle."""
    n_rows, n_cols = map_shape(scan)
    x_step, y_step = step_size_um(scan)
    a, b, category = classify_boundaries(scan, phase, low_angle_deg, sigma3_max_deviation_deg)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    keep = usable[a] & usable[b]
    if ignore_isolated_points:
        _, _, angles = neighbour_misorientations(scan, phase)
        n = n_rows * n_cols
        close = keep & (angles <= isolated_limit_deg)
        n_close = np.bincount(a[close], minlength=n) + np.bincount(b[close], minlength=n)
        n_usable = np.bincount(a[keep], minlength=n) + np.bincount(b[keep], minlength=n)
        isolated = usable & (n_close == 0) & (n_usable >= 2)
        keep &= ~isolated[a] & ~isolated[b]
    a, b, category = a[keep], b[keep], category[keep]
    horizontal = (b - a) == 1                      # left-right pair: their shared edge is vertical
    pairs = pd.DataFrame({"point_a": a, "point_b": b, "category": category,
                          "length_um": np.where(horizontal, y_step, x_step), "horizontal": horizontal})
    if surface is not None:
        depth, along = surface["depth_um"].ravel(), surface["along_um"].ravel()
        pairs["depth_um"] = 0.5 * (depth[a] + depth[b])
        pairs["along_um"] = 0.5 * (along[a] + along[b])
    return pairs


def boundary_depth_table(scan, surface, band_um=20.0, max_depth_um=None, bulk_depth_um=None,
                         block_um=None, n_bootstrap=2000, min_pairs=200, seed=0, phase=1,
                         low_angle_deg=LOW_ANGLE_DEG, sigma3_max_deviation_deg=None,
                         ignore_isolated_points=False, isolated_limit_deg=5.0):
    """One row per depth band: see the top of this file."""
    x_step, y_step = step_size_um(scan)
    point_band, point_block, edges, n_blocks, block_um = bands_and_strips(surface, band_um, max_depth_um, block_um)
    n_bands = len(edges) - 1
    weights = bootstrap_weights(n_blocks, n_bootstrap, seed)
    pairs = boundary_pairs(scan, surface, phase, low_angle_deg, sigma3_max_deviation_deg,
                           ignore_isolated_points, isolated_limit_deg)

    # band and strip of every pair (same edges and strips as the points)
    pair_depth = pairs["depth_um"].to_numpy()
    pair_band = np.full(len(pairs), -1)
    inside = np.isfinite(pair_depth) & (pair_depth < edges[-1])
    pair_band[inside] = np.minimum((pair_depth[inside] // band_um).astype(int), n_bands - 1)
    pair_block = np.clip((pairs["along_um"].to_numpy() // block_um).astype(int), 0, n_blocks - 1)

    def per_group_and_strip(group, block, weight, n_groups):
        """Sum of weight per (group, strip); group -1 = left out."""
        ok = group >= 0
        index = group[ok] * n_blocks + block[ok]
        return np.bincount(index, weights=weight[ok], minlength=n_groups * n_blocks).reshape(n_groups, n_blocks)

    category = pairs["category"].to_numpy()
    length = pairs["length_um"].to_numpy()
    along_surface = pairs["horizontal"].to_numpy() == (surface["surface_side"] in ("top", "bottom"))
    step_along = surface["step_along_um"]
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    in_sample = usable & np.isfinite(surface["depth_um"].ravel())
    one_per_pair = np.ones(len(pairs))

    hagb_not_twin = (category == HAGB) | (category == SIGMA9)

    def sums(group, n_groups):
        """Per (group, strip) for the pairs: every numerator and denominator needed below."""
        total = lambda weight: per_group_and_strip(group, pair_block, weight, n_groups)
        return {
            "n_pairs": total(one_per_pair),
            "LAGB": total(np.where(category == LAGB, length, 0.0)),
            "HAGB": total(np.where(hagb_not_twin, length, 0.0)),
            "Sigma3": total(np.where(category == SIGMA3, length, 0.0)),
            "line_um": total(np.where(along_surface, step_along, 0.0)),
            "crossings": total(np.where(along_surface & (category >= HAGB), 1.0, 0.0)),
            "crossings_no_twins": total(np.where(along_surface & hagb_not_twin, 1.0, 0.0)),
        }

    s = sums(pair_band, n_bands)
    point_area = np.where(in_sample, x_step * y_step, 0.0)
    area = per_group_and_strip(point_band, point_block, point_area, n_bands)
    if bulk_depth_um is not None:                     # the bulk window is one extra "band"
        lo, hi = bulk_depth_um
        pair_in_bulk = np.where(np.isfinite(pair_depth) & (pair_depth >= lo) & (pair_depth < hi), 0, -1)
        point_depth = surface["depth_um"].ravel()
        point_in_bulk = np.where(np.isfinite(point_depth) & (point_depth >= lo) & (point_depth < hi), 0, -1)
        bulk_sums = {k: v[0] for k, v in sums(pair_in_bulk, 1).items()}
        bulk_area = per_group_and_strip(point_in_bulk, point_block, point_area, 1)[0]
        if bulk_sums["n_pairs"].sum() < min_pairs:
            raise ValueError(f"Fewer than {min_pairs} indexed pairs in the bulk window {bulk_depth_um} µm.")

    table = pd.DataFrame({"depth_lo_um": edges[:-1], "depth_hi_um": edges[1:],
                          "depth_mid_um": 0.5 * (edges[:-1] + edges[1:]),
                          "n_pairs": s["n_pairs"].sum(axis=1).astype(int),
                          "indexed_area_um2": area.sum(axis=1)})
    if bulk_depth_um is not None:
        table["in_bulk_window"] = (table["depth_hi_um"] > lo) & (table["depth_lo_um"] < hi)
    too_few = table["n_pairs"].to_numpy() < min_pairs

    def add(name, numerator, denominator, bulk_numerator=None, bulk_denominator=None):
        add_ratio_columns(table, name, numerator, denominator, weights, too_few,
                          None if bulk_depth_um is None else (bulk_numerator, bulk_denominator))

    b = bulk_sums if bulk_depth_um is not None else {k: None for k in s}
    ba = bulk_area if bulk_depth_um is not None else None
    add("LAGB_per_um", s["LAGB"], area, b["LAGB"], ba)
    add("HAGB_per_um", s["HAGB"], area, b["HAGB"], ba)
    add("Sigma3_per_um", s["Sigma3"], area, b["Sigma3"], ba)
    add("sigma3_fraction_of_HAGB", s["Sigma3"], s["Sigma3"] + s["HAGB"],
        b["Sigma3"], None if ba is None else b["Sigma3"] + b["HAGB"])
    add("intercept_um", s["line_um"], s["crossings"], b["line_um"], b["crossings"])
    add("intercept_no_twins_um", s["line_um"], s["crossings_no_twins"], b["line_um"], b["crossings_no_twins"])
    return table
