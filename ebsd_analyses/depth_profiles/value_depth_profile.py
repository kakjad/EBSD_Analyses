"""
Depth profile of any per-point map (KAM, GND, GROD, pattern quality, ...): its
mean in depth bands below the surface, with a 95 % confidence interval, and
how far it is raised above the undeformed bulk.

HOW TO USE (in main.py)

    from ebsd_analyses.depth_profiles.surface_depth import find_surface
    from ebsd_analyses.depth_profiles.value_depth_profile import (
        depth_profile_table, affected_depth_um, unindexed_layer_um, save_depth_profile_plot)
    from ebsd_analyses.kam.kam_map import kam_map
    from ebsd_analyses.gnd.gnd_map import gnd_map

    surface = find_surface(scan, surface_side="bottom")
    maps = {"KAM_deg": kam_map(scan, order=3), "GND_m-2": gnd_map(scan, "fcc", order=3)}
    table = depth_profile_table(surface, maps, band_um=10, bulk_depth_um=(400, 600))
    table.to_csv("depth_profile.csv", index=False)
    print(affected_depth_um(table, "KAM_deg"))       # deepest band clearly above the bulk (µm)
    print(unindexed_layer_um(table))                  # surface layer that could not be indexed (µm)
    save_depth_profile_plot(table, "KAM_deg", "KAM_vs_depth.png", ylabel="KAM (°)")

WHAT IT CALCULATES (one row per depth band, depth_lo_um <= depth < depth_hi_um)
  n_points            sample points in the band (mount left out)
  indexed_fraction    share of them that are indexed; a damaged surface layer
                      shows up as a dip
  for every map NAME in `maps`:
  NAME                band mean (points without a value, NaN, are ignored)
  NAME_ci_low, NAME_ci_high      95 % confidence interval of the mean
  NAME_n, NAME_median, NAME_std  number of values, median, standard deviation
  NAME_strips         number of strips (see below) with values in the band
  with bulk_depth_um = (lo, hi), also:
  in_bulk_window      True for bands that overlap the bulk window
  NAME_bulk           mean over the bulk window (one number, repeated)
  NAME_excess         band mean - bulk mean, with NAME_excess_ci_low / _ci_high

CONFIDENCE INTERVALS: spatial block bootstrap
  Neighbouring points are not independent (they sit in the same grains), so a
  textbook standard error would be far too small. Instead the map is cut into
  strips block_um wide along the surface (default: 20 equal strips, e.g. 50 µm
  for a 1 mm wide map), each running through all depths. Strips should be
  wider than the grains. The strips are drawn with replacement n_bootstrap times (default
  2000) and the band means recomputed; the 2.5th and 97.5th percentiles give
  the 95 % interval (moving/block bootstrap: Kuensch, Ann. Statist. 17 (1989)
  1217). The same drawn strips are used for every band and for the bulk, so
  the interval of the excess includes the strip-to-strip correlation.
  A band with values in fewer than 5 strips (e.g. a deep band reached only
  under a dip of the surface) gets no interval (NaN), and so never counts
  for the affected depth.

AFFECTED DEPTH
  affected_depth_um(table, NAME): the bottom of the deepest band (above the
  bulk window) whose excess over the bulk has a 95 % lower bound above zero,
  i.e. how deep the value is clearly raised. 0 if no band is; NaN without a
  bulk window or without a bulk value. With many points per band even a tiny excess is "clear", so
  look at its size too: min_excess (same unit as the value) only counts bands
  whose lower bound is above it, e.g. min_excess=0.1 * bulk value for 10 %.
  unindexed_layer_um(table): thickness of the surface layer that cannot be
  indexed: the top of the first band (from the surface) in which at least
  min_indexed_fraction (default 0.5) of the sample points are indexed.

NOTES
  - Every point counts once, so a band mean is area-weighted: big grains
    count more than small ones.
  - Bands with fewer than min_points values get NaN statistics.
  - Orientation noise raises KAM and GND at every depth; the bulk value shows
    that floor, so report the excess, not only the absolute values.
  - Fewer than ~10 strips gives unreliable intervals; a warning is printed
    below 5.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ebsd_analyses.crystal.plot_style import journal_style, save_figure, FIGURE_SIZE, COLOURS

MIN_STRIPS = 5           # a band's interval needs data in at least this many strips


def bands_and_strips(surface, band_um, max_depth_um, block_um):
    """Band and strip number of every point (-1 = outside), the band edges, the number of strips
    and the strip width used."""
    depth = surface["depth_um"].ravel()
    along = surface["along_um"].ravel()
    if block_um is None:                                  # 20 strips across the map
        block_um = float(np.nanmax(along) + 0.5 * surface["step_along_um"]) / 20
    if max_depth_um is None:                              # every point, including the deepest
        n_bands = int(np.nanmax(depth) // band_um) + 1
    else:
        n_bands = int(np.ceil(max_depth_um / band_um))
    edges = np.arange(n_bands + 1) * band_um
    band = np.full(depth.shape, -1)
    inside = np.isfinite(depth) & (depth < edges[-1])
    band[inside] = np.minimum((depth[inside] // band_um).astype(int), n_bands - 1)
    block = (along // block_um).astype(int)
    n_blocks = int(block.max()) + 1
    if n_blocks < 5:
        warnings.warn(f"Only {n_blocks} strips of {block_um} µm along the surface: the confidence "
                      "intervals are unreliable. Use a smaller block_um or a wider map.")
    return band, block, edges, n_blocks, block_um


def bootstrap_weights(n_blocks, n_bootstrap, seed):
    """How often each strip is drawn in each bootstrap replicate: (n_bootstrap, n_blocks)."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_blocks, size=(n_bootstrap, n_blocks))
    weights = np.zeros((n_bootstrap, n_blocks))
    np.add.at(weights, (np.repeat(np.arange(n_bootstrap), n_blocks), picks.ravel()), 1.0)
    return weights


def sums_per_strip(group, block, values, n_groups, n_blocks):
    """Sum and count of values per (group, strip): two (n_groups, n_blocks) arrays."""
    ok = (group >= 0) & np.isfinite(values)
    index = group[ok] * n_blocks + block[ok]
    sums = np.bincount(index, weights=values[ok], minlength=n_groups * n_blocks)
    counts = np.bincount(index, minlength=n_groups * n_blocks)
    return sums.reshape(n_groups, n_blocks), counts.reshape(n_groups, n_blocks).astype(float)


def depth_profile_table(surface, maps, band_um=10.0, max_depth_um=None, bulk_depth_um=None,
                        block_um=None, n_bootstrap=2000, min_points=20, seed=0):
    """One row per depth band: see the top of this file. maps = {name: (rows, cols) array}."""
    band, block, edges, n_blocks, block_um = bands_and_strips(surface, band_um, max_depth_um, block_um)
    n_bands = len(edges) - 1
    depth = surface["depth_um"].ravel()
    indexed = surface["indexed"].ravel()
    weights = bootstrap_weights(n_blocks, n_bootstrap, seed)

    table = pd.DataFrame({"depth_lo_um": edges[:-1], "depth_hi_um": edges[1:],
                          "depth_mid_um": 0.5 * (edges[:-1] + edges[1:])})
    in_band = band >= 0
    table["n_points"] = np.bincount(band[in_band], minlength=n_bands)
    with np.errstate(invalid="ignore", divide="ignore"):
        table["indexed_fraction"] = (np.bincount(band[in_band], weights=indexed[in_band], minlength=n_bands)
                                     / table["n_points"].to_numpy())
    if bulk_depth_um is not None:
        lo, hi = bulk_depth_um
        table["in_bulk_window"] = (table["depth_hi_um"] > lo) & (table["depth_lo_um"] < hi)
        table["bulk_window_lo_um"], table["bulk_window_hi_um"] = lo, hi
        bulk = (np.isfinite(depth) & (depth >= lo) & (depth < hi)).astype(int) - 1     # 0 = bulk, -1 = not

    for name, values in maps.items():
        v = np.asarray(values, dtype=np.float64).ravel()
        if v.shape != depth.shape:
            raise ValueError(f"maps[{name!r}] has {v.size} points; the scan has {depth.size}.")
        sums, counts = sums_per_strip(band, block, v, n_bands, n_blocks)
        bulk_sums = None
        if bulk_depth_um is not None:
            bulk_sums, bulk_counts = sums_per_strip(bulk, block, v, 1, n_blocks)
            if bulk_counts.sum() < min_points:
                raise ValueError(f"Fewer than {min_points} values of {name} in the bulk window {bulk_depth_um} µm.")
        table[f"{name}_n"] = counts.sum(axis=1).astype(int)
        few = table[f"{name}_n"].to_numpy() < min_points
        add_ratio_columns(table, name, sums, counts, weights, few,
                          None if bulk_sums is None else (bulk_sums[0], bulk_counts[0]))
        stats = pd.DataFrame({"band": band[in_band], "v": v[in_band]}).groupby("band")["v"]
        table[f"{name}_median"] = np.where(few, np.nan, stats.median().reindex(range(n_bands)).to_numpy())
        table[f"{name}_std"] = np.where(few, np.nan, stats.std().reindex(range(n_bands)).to_numpy())
    return table


def _ratio_percentiles(numerator_sums, denominator_sums):
    """2.5th and 97.5th percentiles over bootstrap replicates (rows); NaN where more than 2.5 % of
    the replicates have a zero denominator (the ratio cannot be estimated then)."""
    undefined = denominator_sums == 0
    ratio = numerator_sums / np.where(undefined, 1.0, denominator_sums)
    ratio[undefined] = np.nan
    low, high = np.nanpercentile(ratio, [2.5, 97.5], axis=0)
    unreliable = undefined.mean(axis=0) > 0.025
    return np.where(unreliable, np.nan, low), np.where(unreliable, np.nan, high), ratio


def add_ratio_columns(table, name, numerator, denominator, weights, too_few, bulk=None, min_strips=MIN_STRIPS):
    """Add NAME = sum(numerator) / sum(denominator) per band, its 95 % block-bootstrap interval
    NAME_ci_low / NAME_ci_high, and, if bulk = (bulk_numerator, bulk_denominator) per strip is
    given, NAME_bulk, NAME_excess and its interval. numerator, denominator: (n_bands, n_strips)
    sums per band and strip. A band mean is the special case numerator = sum of values,
    denominator = number of values. Bands where too_few is True, or whose denominator is zero,
    get NaN. Intervals need data in at least min_strips strips (NAME_strips); otherwise NaN."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # bands with no data at all give NaN
        total = denominator.sum(axis=1)
        value = np.where(total > 0, numerator.sum(axis=1) / np.where(total > 0, total, 1.0), np.nan)
        strips = (denominator > 0).sum(axis=1)
        no_interval = too_few | (strips < min_strips)
        low, high, boot = _ratio_percentiles(weights @ numerator.T, weights @ denominator.T)
        table[name] = np.where(too_few, np.nan, value)
        table[f"{name}_strips"] = strips
        table[f"{name}_ci_low"] = np.where(no_interval, np.nan, low)
        table[f"{name}_ci_high"] = np.where(no_interval, np.nan, high)
        if bulk is not None:
            bulk_numerator, bulk_denominator = bulk
            if bulk_denominator.sum() == 0 or (bulk_denominator > 0).sum() < min_strips:
                warnings.warn(f"{name}: the bulk window has no data or data in fewer than {min_strips} "
                              "strips; no bulk comparison.")
                bulk_value, ex_low, ex_high = np.nan, np.full(len(value), np.nan), np.full(len(value), np.nan)
            else:
                bulk_value = bulk_numerator.sum() / bulk_denominator.sum()
                bulk_boot = (weights @ bulk_numerator) / np.where(weights @ bulk_denominator > 0,
                                                                  weights @ bulk_denominator, np.nan)
                ex_low, ex_high = np.nanpercentile(boot - bulk_boot[:, None], [2.5, 97.5], axis=0)
            table[f"{name}_bulk"] = bulk_value
            table[f"{name}_excess"] = table[name] - table[f"{name}_bulk"]
            table[f"{name}_excess_ci_low"] = np.where(no_interval | np.isnan(low), np.nan, ex_low)
            table[f"{name}_excess_ci_high"] = np.where(no_interval | np.isnan(low), np.nan, ex_high)


def affected_depth_um(table, name, min_excess=0.0):
    """Bottom of the deepest band above the bulk window whose excess is clearly (95 %) above min_excess."""
    if f"{name}_excess_ci_low" not in table or table[f"{name}_bulk"].isna().all():
        return float("nan")
    above_bulk = table["depth_hi_um"] <= table["bulk_window_lo_um"].iloc[0]
    raised = table[above_bulk & (table[f"{name}_excess_ci_low"] > min_excess)]
    return float(raised["depth_hi_um"].max()) if len(raised) else 0.0


def unindexed_layer_um(table, min_indexed_fraction=0.5):
    """Top of the first band (from the surface) in which at least min_indexed_fraction is indexed."""
    good = table[(table["n_points"] > 0) & (table["indexed_fraction"] >= min_indexed_fraction)]
    return float(good["depth_lo_um"].iloc[0]) if len(good) else float("nan")


def save_depth_profile_plot(table, name, out_path, ylabel=None, log_scale=False, max_depth_um=None):
    """Save one column of a depth-profile table (this module's or boundary_depth_profile's) vs
    depth, with its 95 % intervals and the bulk value (dashed) if there is one."""
    rows = table if max_depth_um is None else table[table["depth_mid_um"] <= max_depth_um]
    mean = rows[name].to_numpy()
    error = np.vstack([mean - rows[f"{name}_ci_low"].to_numpy(), rows[f"{name}_ci_high"].to_numpy() - mean])
    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.errorbar(rows["depth_mid_um"], mean, yerr=error, fmt="o-", color=COLOURS[0],
                    markeredgecolor="black", ecolor="black", elinewidth=1.0, label="depth band (95 % CI)")
        if f"{name}_bulk" in rows:
            ax.axhline(rows[f"{name}_bulk"].iloc[0], color="black", linestyle="--", label="bulk")
            ax.legend(loc="best")
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("Depth below surface (µm)")
        ax.set_ylabel(ylabel or name)
        ax.set_xlim(left=0)
        return save_figure(fig, out_path)


def save_indexed_fraction_plot(table, out_path, max_depth_um=None):
    """Save the indexed fraction vs depth (a damaged surface layer shows as a dip)."""
    rows = table if max_depth_um is None else table[table["depth_mid_um"] <= max_depth_um]
    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.plot(rows["depth_mid_um"], rows["indexed_fraction"], "o-", color=COLOURS[1], markeredgecolor="black")
        ax.set_xlabel("Depth below surface (µm)")
        ax.set_ylabel("Indexed fraction")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.02)
        return save_figure(fig, out_path)
