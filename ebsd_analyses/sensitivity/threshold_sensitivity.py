"""
How much do the key numbers change when one processing setting is changed?
Each setting is changed on its own while all others stay at their baseline
value (a one-at-a-time sensitivity check). A difference between two samples
is only convincing if it is larger than these changes.

HOW TO USE (in main.py)

    from ebsd_analyses.sensitivity.threshold_sensitivity import threshold_sensitivity_table, relative_change_table

    table = threshold_sensitivity_table(scan, structure="fcc", kam_order=3)
    table.to_csv("threshold_sensitivity.csv", index=False)
    relative_change_table(table).to_csv("threshold_sensitivity_percent.csv", index=False)

    # only one depth window of a cross-section (see depth_profiles):
    from ebsd_analyses.depth_profiles.surface_depth import find_surface
    surface = find_surface(scan, "bottom")
    table = threshold_sensitivity_table(scan, "fcc", surface=surface, depth_window_um=(10, 50))

SETTINGS VARIED (baseline in [brackets]; change them with the keyword arguments)
  indexed limit       .ang: minimum CI 0.05, [the value used when reading], 0.2
                      .bcf: maximum MAD 0.75 x, [1 x], 1.25 x Esprit's limit
  KAM boundary limit  3, [5], 10 deg
  LAGB lower limit    [2], 3, 5 deg
  Sigma-3 limit       3, 5 deg, [Brandon, 8.66 deg]
  grain threshold     10, [15], 20 deg
  GOS threshold       1, [2], 3 deg
  orientation noise   [none], +-0.5 deg added (ebsd_analyses/sensitivity/orientation_noise.py)

KEY NUMBERS (one column each)
  indexed_fraction
  KAM_mean_deg, GND_mean_m-2          (kam_order, structure)
  LAGB_per_um, HAGB_per_um, Sigma3_per_um, sigma3_fraction_of_HAGB
                                      boundary length per area, as in depth_profiles
  n_grains                            all grains
  mean_ECD_um                         grains not touching the map edge
  recrystallized_fraction             area fraction of grains with GOS below the threshold
  With surface and depth_window_um, every number except the three grain
  numbers uses only the points (and neighbour pairs) in that depth window;
  the grain numbers are always for the whole map.

THE TABLE: one row per variant: variant (a short name), setting, value, then
the key numbers. A setting changes only the numbers that depend on it; the
others are copied from the baseline. relative_change_table gives the change
of every number in percent of the baseline.

NOTES
  - Several minutes for a large map: every variant reruns the analyses it
    affects.
  - The grain-based numbers need a cubic or other phase with known symmetry,
    like the grain packages themselves.
"""

import numpy as np
import pandas as pd

from ebsd_analyses.boundaries.boundary_map import LOW_ANGLE_DEG
from ebsd_analyses.crystal.grain_math import segment_grains, DEFAULT_THRESHOLD_DEG, DEFAULT_MIN_POINTS
from ebsd_analyses.crystal.orientation_math import burgers_vector_m, kernel_distance_um, step_size_um
from ebsd_analyses.depth_profiles.boundary_depth_profile import boundary_pairs, LAGB, HAGB, SIGMA3, SIGMA9
from ebsd_analyses.grain_size.grain_size import grain_size_table
from ebsd_analyses.kam.kam_map import kam_map
from ebsd_analyses.recrystallization.recrystallized_fraction import classify_grains
from ebsd_analyses.sensitivity.orientation_noise import add_orientation_noise

KEY_NUMBERS = ["indexed_fraction", "KAM_mean_deg", "GND_mean_m-2", "LAGB_per_um", "HAGB_per_um",
               "Sigma3_per_um", "sigma3_fraction_of_HAGB", "n_grains", "mean_ECD_um", "recrystallized_fraction"]
GROUPS = {                    # which key numbers each group of analyses produces
    "indexed": ["indexed_fraction"],
    "kam": ["KAM_mean_deg", "GND_mean_m-2"],
    "boundaries": ["LAGB_per_um", "HAGB_per_um", "Sigma3_per_um", "sigma3_fraction_of_HAGB"],
    "grains": ["n_grains", "mean_ECD_um", "recrystallized_fraction"],
}


def _with_indexed_limit(scan, limit):
    """A copy of the scan with the indexed flag recomputed for a new limit (.ang: min CI; .bcf: max MAD)."""
    out = scan.copy()
    out.attrs = dict(scan.attrs)
    if "CI" in scan.columns:
        out["indexed"] = (scan["CI"] >= limit) & (scan["phase"] > 0)
    else:
        out["indexed"] = (scan["phase"] > 0) & (scan["bands"] >= scan.attrs["min_bands"]) & (scan["mad"] <= limit)
    return out


def _key_numbers(scan, structure, s, groups, surface, depth_window_um, phase):
    """The key numbers of the requested groups for settings s (a dict)."""
    x_step, y_step = step_size_um(scan)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    if surface is not None and depth_window_um is not None:
        lo, hi = depth_window_um
        depth = surface["depth_um"].ravel()
        in_window = np.isfinite(depth) & (depth >= lo) & (depth < hi)
    else:
        in_window = np.ones(len(scan), dtype=bool)
    out = {}
    if "indexed" in groups:
        out["indexed_fraction"] = float(usable[in_window].mean())
    if "kam" in groups:
        kam = kam_map(scan, s["kam_order"], s["kam_max_angle_deg"], phase).ravel()[in_window]
        b = burgers_vector_m(scan.attrs["phases"][phase]["lattice_constants"][0], structure)
        u = kernel_distance_um(scan, s["kam_order"]) * 1e-6
        out["KAM_mean_deg"] = float(np.nanmean(kam))
        out["GND_mean_m-2"] = float(np.nanmean(2 * np.radians(kam) / (b * u)))
    if "boundaries" in groups:
        pairs = boundary_pairs(scan, surface, phase, s["low_angle_deg"], s["sigma3_max_deviation_deg"])
        if surface is not None and depth_window_um is not None:
            d = pairs["depth_um"].to_numpy()
            pairs = pairs[np.isfinite(d) & (d >= lo) & (d < hi)]
        area = (usable & in_window).sum() * x_step * y_step
        c, length = pairs["category"].to_numpy(), pairs["length_um"].to_numpy()
        twin = length[c == SIGMA3].sum()
        other_high = length[(c == HAGB) | (c == SIGMA9)].sum()
        out["LAGB_per_um"] = length[c == LAGB].sum() / area
        out["HAGB_per_um"] = other_high / area
        out["Sigma3_per_um"] = twin / area
        out["sigma3_fraction_of_HAGB"] = twin / (twin + other_high) if twin + other_high else np.nan
    if "grains" in groups:
        ids = segment_grains(scan, s["grain_threshold_deg"], s["min_grain_points"], phase)
        sizes = grain_size_table(scan, ids)
        inner = sizes[~sizes["touches_edge"]]
        grains = classify_grains(scan, s["gos_threshold_deg"], ids)
        out["n_grains"] = int(ids.max())
        out["mean_ECD_um"] = float(inner["ecd_um"].mean()) if len(inner) else np.nan
        out["recrystallized_fraction"] = float(grains.loc[grains["recrystallized"], "area_um2"].sum()
                                               / grains["area_um2"].sum())
    return out


def threshold_sensitivity_table(scan, structure, kam_order=1, kam_max_angle_deg=5.0,
                                low_angle_deg=LOW_ANGLE_DEG, grain_threshold_deg=DEFAULT_THRESHOLD_DEG,
                                min_grain_points=DEFAULT_MIN_POINTS, gos_threshold_deg=2.0,
                                surface=None, depth_window_um=None, phase=1, seed=0,
                                indexed_limits=None, kam_max_angles_deg=(3.0, 10.0), low_angles_deg=(3.0, 5.0),
                                sigma3_limits_deg=(3.0, 5.0), grain_thresholds_deg=(10.0, 20.0),
                                gos_thresholds_deg=(1.0, 3.0), noise_deg=0.5):
    """One row per variant, one column per key number; see the top of this file."""
    base = dict(kam_order=kam_order, kam_max_angle_deg=kam_max_angle_deg, low_angle_deg=low_angle_deg,
                sigma3_max_deviation_deg=None, grain_threshold_deg=grain_threshold_deg,
                min_grain_points=min_grain_points, gos_threshold_deg=gos_threshold_deg)
    baseline = _key_numbers(scan, structure, base, list(GROUPS), surface, depth_window_um, phase)
    rows = [{"variant": "baseline", "setting": "-", "value": "-", **baseline}]

    def run(variant, setting, value, groups, changes=None, variant_scan=None):
        numbers = dict(baseline)
        numbers.update(_key_numbers(variant_scan if variant_scan is not None else scan, structure,
                                    {**base, **(changes or {})}, groups, surface, depth_window_um, phase))
        rows.append({"variant": variant, "setting": setting, "value": value, **numbers})
        print(f"  sensitivity: {variant} done")

    # indexed limit (changes everything)
    if "CI" in scan.columns:
        setting, limits = "minimum CI", indexed_limits or (0.05, 0.2)
    elif "mad" in scan.columns and "max_mad" in scan.attrs:
        setting = "maximum MAD"
        limits = indexed_limits or (0.75 * scan.attrs["max_mad"], 1.25 * scan.attrs["max_mad"])
    else:
        setting, limits = None, ()
    for limit in limits:
        run(f"{setting} {limit:g}", setting, limit, list(GROUPS), variant_scan=_with_indexed_limit(scan, limit))
    for angle in kam_max_angles_deg:
        run(f"KAM limit {angle:g} deg", "KAM boundary limit (deg)", angle, ["kam"], {"kam_max_angle_deg": angle})
    for angle in low_angles_deg:
        run(f"LAGB from {angle:g} deg", "LAGB lower limit (deg)", angle, ["boundaries"], {"low_angle_deg": angle})
    for angle in sigma3_limits_deg:
        run(f"Sigma-3 within {angle:g} deg", "Sigma-3 limit (deg)", angle, ["boundaries"],
            {"sigma3_max_deviation_deg": angle})
    for angle in grain_thresholds_deg:
        run(f"grains at {angle:g} deg", "grain threshold (deg)", angle, ["grains"], {"grain_threshold_deg": angle})
    for angle in gos_thresholds_deg:
        run(f"GOS below {angle:g} deg", "GOS threshold (deg)", angle, ["grains"], {"gos_threshold_deg": angle})
    if noise_deg:
        run(f"noise +-{noise_deg:g} deg", "added orientation noise (deg)", noise_deg, list(GROUPS),
            variant_scan=add_orientation_noise(scan, noise_deg, seed))
    return pd.DataFrame(rows)


def relative_change_table(table):
    """The same table with every key number as a percent change from the baseline row."""
    out = table[["variant", "setting", "value"]].copy()
    base = table.iloc[0]
    for column in KEY_NUMBERS:
        if column in table:
            with np.errstate(invalid="ignore", divide="ignore"):
                out[column] = 100.0 * (table[column].astype(float) - float(base[column])) / float(base[column])
    return out
