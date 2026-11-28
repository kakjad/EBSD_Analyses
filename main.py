"""
EBSD_Analyses: example pipeline. Analyses one EBSD/TKD scan and saves every
chosen map and table.

HOW TO USE
  1. In SETTINGS, set DATA_FILE to your scan (.bcf or .ang) and STRUCTURE to
     "fcc" or "bcc".
  2. In WHICH ANALYSES TO RUN, set each switch to True or False.
  3. Run this file (in PyCharm: right-click in the editor -> Run 'main').
  Results go to results/<scan name>/ : PNG maps, CSV tables, summary.txt
  (key numbers plus every setting used, so the run can be repeated) and
  key_numbers.csv (the same numbers as a table, for compare_scans.py).
  To compare several scans afterwards, use compare_scans.py.

You normally only edit the two sections at the top. To use one analysis in
your own script instead, see the HOW TO USE block at the top of its module
(e.g. ebsd_analyses/kam/kam_map.py).
"""

from pathlib import Path

# ==============================================================================
# SETTINGS
# ==============================================================================
DATA_FILE = Path(r"C:\path\to\your\scan.bcf")   # .bcf, .h5/.hdf5 (Bruker Esprit), .ang (EDAX/TSL OIM; not ASTAR,
                                                  # see README) or .edaxh5 (EDAX APEX project)
H5_MAP_NAME = None           # .edaxh5 / .h5 files holding several maps: which one (main.py lists them if None)
OUTPUT_DIR = Path("results")                      # a subfolder named after the scan is made inside

STRUCTURE = "fcc"            # "fcc" (Cu, Ni, Al, Ag, Au) or "bcc" (W, Fe, Mo, Nb): needed for GND
MIN_CI = 0.1                 # EDAX (.ang, .edaxh5) only: points with CI below this are "not indexed"

GRAIN_THRESHOLD_DEG = 15.0   # neighbours misoriented by more than this belong to different grains
MIN_GRAIN_POINTS = 10        # smaller regions are not counted as grains (use ~1000 for single-crystal beams)
KAM_ORDER = 3                # KAM/GND neighbour distance in steps; 3 is less noise-dominated than 1
KAM_MAX_ANGLE_DEG = 5.0      # KAM ignores neighbour pairs above this (boundaries)
GOS_THRESHOLD_DEG = 2.0      # grains with GOS below this count as recrystallised
EXCLUDE_EDGE_GRAINS = True   # grain size statistics: leave out grains cut off by the map edge

# Only needed for the two position-based analyses (switched off by default).
# Rows count downward from the top, columns to the right from the left edge, both from 0;
# read them off a map figure (µm divided by the step size).
PROFILE_START = (100, 50)        # (row, column) where the misorientation profile starts
PROFILE_END = (100, 400)         # (row, column) where it ends
REFERENCE_ROWS = (20, 60)        # lattice rotation reference box: rows 20-59 ...
REFERENCE_COLS = (500, 600)      # ... and columns 500-599; must lie inside ONE grain

# Only needed for depth profiles of a cross-section (switched off by default).
SURFACE_SIDE = "bottom"          # map edge where the sample surface is: "top", "bottom", "left" or "right"
MAP_EDGE_IS_SURFACE = False      # False: the map shows mount beyond the surface and the surface is found;
                                 # True: the map edge itself is the surface
DEPTH_BAND_UM = 10.0             # thickness of each depth band (µm)
BULK_DEPTH_UM = None             # depth range of undeformed material, e.g. (500, 800), or None

# ==============================================================================
# WHICH ANALYSES TO RUN (True = run, False = skip)
# ==============================================================================
MAKE_QUALITY_MAPS = True                  # pattern quality / IQ, MAD / CI / fit, phase, indexed points
MAKE_IPF_MAPS = True                      # IPF-X, IPF-Y, IPF-Z and the colour key
MAKE_KAM_MAP = True
MAKE_GND_MAP = True                       # GND density from KAM
MAKE_GRAIN_MAP = True
MAKE_GRAIN_SIZE = True                    # histogram + table
MAKE_GRAIN_SHAPE = True                   # aspect-ratio map + table
MAKE_GROD_MAP = True
MAKE_GOS_MAP = True
MAKE_GAM_MAP = True
MAKE_RECRYSTALLIZATION_MAP = True         # GOS-based recrystallised fraction
MAKE_BOUNDARY_MAP = True                  # LAGB / HAGB / Sigma-3 / Sigma-9 + lengths
MAKE_MISORIENTATION_DISTRIBUTION = True
MAKE_GRAIN_AVERAGE_MAPS = True            # KAM and GND averaged per grain
MAKE_MISORIENTATION_PROFILE = False       # set PROFILE_START / PROFILE_END first
MAKE_LATTICE_ROTATION_MAP = False         # set REFERENCE_ROWS / REFERENCE_COLS first
MAKE_DEPTH_PROFILES = False               # KAM, GND, GROD, indexing, boundaries vs depth; set SURFACE_SIDE first
MAKE_SENSITIVITY_CHECKS = False           # noise floor, step size, thresholds (takes minutes on big maps)

# ==============================================================================
# The pipeline (no need to edit below this line)
# ==============================================================================
import numpy as np
import pandas as pd

from ebsd_analyses.file_readers.ang import read_ang
from ebsd_analyses.file_readers.bruker_bcf import read_bcf
from ebsd_analyses.file_readers.h5 import read_h5
from ebsd_analyses.quality.quality_map import available_quality_columns, save_quality_map
from ebsd_analyses.ipf.ipf_map import save_ipf_map, save_ipf_key
from ebsd_analyses.kam.kam_map import kam_map, save_kam_map
from ebsd_analyses.gnd.gnd_map import gnd_map, save_gnd_map
from ebsd_analyses.grains.grain_map import grain_map, save_grain_map
from ebsd_analyses.grain_size.grain_size import grain_size_table, save_grain_size_histogram
from ebsd_analyses.grain_shape.grain_shape import grain_shape_table, save_aspect_ratio_map
from ebsd_analyses.grod.grod_map import grod_map, save_grod_map
from ebsd_analyses.gos.gos_map import gos_values, save_gos_map
from ebsd_analyses.gam.gam_map import gam_values, save_gam_map
from ebsd_analyses.recrystallization.recrystallized_fraction import classify_grains, save_recrystallization_map
from ebsd_analyses.boundaries.boundary_map import boundary_fractions, save_boundary_map
from ebsd_analyses.boundaries.misorientation_distribution import save_misorientation_distribution
from ebsd_analyses.grain_averages.grain_average_map import save_grain_average_map
from ebsd_analyses.profiles.misorientation_profile import misorientation_profile, save_misorientation_profile, save_profile_line_map
from ebsd_analyses.lattice_rotation.rotation_angle_map import rotation_angle_map, save_rotation_angle_map
from ebsd_analyses.depth_profiles.surface_depth import find_surface, save_surface_check_map
from ebsd_analyses.depth_profiles.value_depth_profile import (depth_profile_table, affected_depth_um, unindexed_layer_um,
                                                save_depth_profile_plot, save_indexed_fraction_plot)
from ebsd_analyses.depth_profiles.boundary_depth_profile import boundary_depth_table
from ebsd_analyses.sensitivity.orientation_noise import noise_floor_table
from ebsd_analyses.sensitivity.step_size import step_size_table, save_step_size_plot
from ebsd_analyses.sensitivity.threshold_sensitivity import threshold_sensitivity_table, relative_change_table


def load_scan(path):
    """Read a scan with the reader that matches its file extension."""
    if not Path(path).exists():
        raise FileNotFoundError(f"DATA_FILE not found: {path}\n"
                                "Set DATA_FILE in the SETTINGS section at the top of main.py to your scan.")
    suffix = Path(path).suffix.lower()
    if suffix == ".bcf":
        return read_bcf(path)
    if suffix == ".ang":
        return read_ang(path, min_ci=MIN_CI)
    if suffix in (".h5", ".hdf5", ".hd5", ".edaxh5"):
        return read_h5(path, map_name=H5_MAP_NAME, min_ci=MIN_CI)
    raise ValueError(f"Don't know how to read '{suffix}' files yet. Supported: .bcf, .ang, .h5, .hdf5, .edaxh5")


def main():
    scan = load_scan(DATA_FILE)
    out = OUTPUT_DIR / DATA_FILE.stem
    out.mkdir(parents=True, exist_ok=True)
    summary = [f"scan: {DATA_FILE}", f"format: {scan.attrs['format']}", f"points: {len(scan)}",
               f"indexed fraction: {scan['indexed'].mean():.3f}", f"phases: {scan.attrs['phases']}",
               f"step (um): x {scan.attrs['x_step']}, y {scan.attrs['y_step']}"]
    print("\n".join(summary))

    def saved(path):
        print(f"  saved {path}")

    key_numbers = {}       # also saved as key_numbers.csv, which compare_scans.py reads

    def record(quantity, value):
        key_numbers[quantity] = value
        summary.append(f"{quantity}: {value:.4g}" if isinstance(value, float) else f"{quantity}: {value}")

    if MAKE_QUALITY_MAPS:
        for column in available_quality_columns(scan):
            saved(save_quality_map(scan, column, out / f"quality_{column}.png"))

    if MAKE_IPF_MAPS:
        for direction in ("x", "y", "z"):
            saved(save_ipf_map(scan, out / f"IPF-{direction.upper()}.png", direction=direction))
        saved(save_ipf_key(scan, out / "IPF_key.png"))

    if MAKE_KAM_MAP:
        saved(save_kam_map(scan, out / f"KAM_order{KAM_ORDER}.png", order=KAM_ORDER, max_angle_deg=KAM_MAX_ANGLE_DEG))
        record(f"KAM order {KAM_ORDER} median (deg)", float(np.nanmedian(kam_map(scan, KAM_ORDER, KAM_MAX_ANGLE_DEG))))

    if MAKE_GND_MAP:
        saved(save_gnd_map(scan, out / f"GND_order{KAM_ORDER}.png", STRUCTURE, order=KAM_ORDER, max_angle_deg=KAM_MAX_ANGLE_DEG))
        record(f"GND from KAM order {KAM_ORDER} median (m^-2)",
               float(np.nanmedian(gnd_map(scan, STRUCTURE, KAM_ORDER, KAM_MAX_ANGLE_DEG))))

    # grains are found once and shared by every grain-based analysis
    grain_based = (MAKE_GRAIN_MAP, MAKE_GRAIN_SIZE, MAKE_GRAIN_SHAPE, MAKE_GROD_MAP, MAKE_GOS_MAP,
                   MAKE_GAM_MAP, MAKE_RECRYSTALLIZATION_MAP, MAKE_GRAIN_AVERAGE_MAPS, MAKE_DEPTH_PROFILES)
    ids = None
    if any(grain_based):
        ids = grain_map(scan, GRAIN_THRESHOLD_DEG, MIN_GRAIN_POINTS)
        record(f"grains (limit {GRAIN_THRESHOLD_DEG:g} deg, at least {MIN_GRAIN_POINTS} points)", int(ids.max()))

    if MAKE_GRAIN_MAP:
        saved(save_grain_map(scan, out / "grains.png", ids, GRAIN_THRESHOLD_DEG))

    if MAKE_GRAIN_SIZE:
        table = grain_size_table(scan, ids)
        table.to_csv(out / "grain_size.csv", index=False)
        saved(out / "grain_size.csv")
        saved(save_grain_size_histogram(scan, out / "grain_size.png", ids, exclude_edge_grains=EXCLUDE_EDGE_GRAINS))
        used = table[~table.touches_edge] if EXCLUDE_EDGE_GRAINS else table
        record(f"mean grain ECD (um, {'edge grains excluded' if EXCLUDE_EDGE_GRAINS else 'all grains'})",
               float(used.ecd_um.mean()))

    if MAKE_GRAIN_SHAPE:
        grain_shape_table(scan, ids).to_csv(out / "grain_shape.csv", index=False)
        saved(out / "grain_shape.csv")
        saved(save_aspect_ratio_map(scan, out / "aspect_ratio.png", ids))

    if MAKE_GROD_MAP:
        saved(save_grod_map(scan, out / "GROD.png", ids))
        record("GROD median (deg)", float(np.nanmedian(grod_map(scan, ids))))

    if MAKE_GOS_MAP:
        saved(save_gos_map(scan, out / "GOS.png", ids))
        record("GOS median over grains (deg)", float(np.nanmedian(gos_values(scan, ids)[0])))

    if MAKE_GAM_MAP:
        saved(save_gam_map(scan, out / "GAM.png", ids))
        record("GAM median over grains (deg)", float(np.nanmedian(gam_values(scan, ids)[0])))

    if MAKE_RECRYSTALLIZATION_MAP:
        table = classify_grains(scan, GOS_THRESHOLD_DEG, ids)
        table.to_csv(out / "recrystallization.csv", index=False)
        saved(out / "recrystallization.csv")
        saved(save_recrystallization_map(scan, out / "recrystallized.png", GOS_THRESHOLD_DEG, ids))
        fraction = table.loc[table.recrystallized, "area_um2"].sum() / table["area_um2"].sum()
        record(f"recrystallised area fraction (GOS < {GOS_THRESHOLD_DEG:g} deg)", float(fraction))

    if MAKE_BOUNDARY_MAP:
        saved(save_boundary_map(scan, out / "boundaries.png"))
        result = boundary_fractions(scan)
        pd.DataFrame({"length_um": result["length_um"],
                      "fraction_of_all_boundaries": result["fraction_of_all_boundaries"]}).to_csv(out / "boundaries.csv")
        saved(out / "boundaries.csv")
        record("Sigma-3 fraction of HAGB length", float(result["sigma3_fraction_of_HAGB"]))

    if MAKE_MISORIENTATION_DISTRIBUTION:
        saved(save_misorientation_distribution(scan, out / "misorientation_distribution.png"))

    if MAKE_GRAIN_AVERAGE_MAPS:
        saved(save_grain_average_map(scan, out / "grain_average_KAM.png", "kam", grain_ids=ids, order=KAM_ORDER))
        saved(save_grain_average_map(scan, out / "grain_average_GND.png", "gnd", structure=STRUCTURE,
                                     grain_ids=ids, order=KAM_ORDER))

    if MAKE_MISORIENTATION_PROFILE:
        saved(save_profile_line_map(scan, PROFILE_START, PROFILE_END, out / "profile_line.png"))
        saved(save_misorientation_profile(scan, PROFILE_START, PROFILE_END, out / "profile.png"))
        misorientation_profile(scan, PROFILE_START, PROFILE_END).to_csv(out / "profile.csv", index=False)
        saved(out / "profile.csv")

    if MAKE_LATTICE_ROTATION_MAP:
        saved(save_rotation_angle_map(scan, REFERENCE_ROWS, REFERENCE_COLS, out / "rotation_angle.png"))
        record("lattice rotation median (deg)",
               float(np.nanmedian(rotation_angle_map(scan, REFERENCE_ROWS, REFERENCE_COLS))))

    if MAKE_DEPTH_PROFILES:
        surface = find_surface(scan, SURFACE_SIDE, map_edge_is_surface=MAP_EDGE_IS_SURFACE)
        saved(save_surface_check_map(scan, surface, out / "surface_check.png"))      # check this by eye
        maps = {"KAM_deg": kam_map(scan, KAM_ORDER, KAM_MAX_ANGLE_DEG),
                "GND_m-2": gnd_map(scan, STRUCTURE, KAM_ORDER, KAM_MAX_ANGLE_DEG),
                "GROD_deg": grod_map(scan, ids)}
        table = depth_profile_table(surface, maps, band_um=DEPTH_BAND_UM, bulk_depth_um=BULK_DEPTH_UM)
        table.to_csv(out / "depth_profile.csv", index=False)
        saved(out / "depth_profile.csv")
        for name, label in [("KAM_deg", "KAM (°)"), ("GND_m-2", "GND density (m$^{-2}$)"), ("GROD_deg", "GROD (°)")]:
            saved(save_depth_profile_plot(table, name, out / f"{name}_vs_depth.png", ylabel=label))
        saved(save_indexed_fraction_plot(table, out / "indexed_fraction_vs_depth.png"))
        boundaries = boundary_depth_table(scan, surface, band_um=DEPTH_BAND_UM, bulk_depth_um=BULK_DEPTH_UM)
        boundaries.to_csv(out / "boundaries_vs_depth.csv", index=False)
        saved(out / "boundaries_vs_depth.csv")
        for name, label in [("sigma3_fraction_of_HAGB", "Σ3 fraction of HAGB length"),
                            ("LAGB_per_um", "LAGB length per area (µm$^{-1}$)"),
                            ("intercept_um", "Mean linear intercept (µm)")]:
            saved(save_depth_profile_plot(boundaries, name, out / f"{name}_vs_depth.png", ylabel=label))
        record("surface tilt (deg)", surface["tilt_deg"])
        record("unindexed surface layer (um)", unindexed_layer_um(table))
        if BULK_DEPTH_UM is not None:
            record("KAM clearly above bulk down to (um)", affected_depth_um(table, "KAM_deg"))
            record("GROD clearly above bulk down to (um)", affected_depth_um(table, "GROD_deg"))

    if MAKE_SENSITIVITY_CHECKS:
        table = noise_floor_table(scan, KAM_ORDER, KAM_MAX_ANGLE_DEG, STRUCTURE)
        table.to_csv(out / "noise_floor.csv", index=False)
        saved(out / "noise_floor.csv")
        record("noise that alone would give the measured KAM (deg)", float(table["noise_equivalent_deg"].iloc[0]))
        table = step_size_table(scan, STRUCTURE, order=KAM_ORDER, max_angle_deg=KAM_MAX_ANGLE_DEG)
        table.to_csv(out / "step_size.csv", index=False)
        saved(out / "step_size.csv")
        saved(save_step_size_plot(table, out / "GND_vs_step_size.png"))
        table = threshold_sensitivity_table(scan, STRUCTURE, kam_order=KAM_ORDER, kam_max_angle_deg=KAM_MAX_ANGLE_DEG,
                                            grain_threshold_deg=GRAIN_THRESHOLD_DEG, min_grain_points=MIN_GRAIN_POINTS,
                                            gos_threshold_deg=GOS_THRESHOLD_DEG)
        table.to_csv(out / "threshold_sensitivity.csv", index=False)
        relative_change_table(table).to_csv(out / "threshold_sensitivity_percent.csv", index=False)
        saved(out / "threshold_sensitivity.csv")
        saved(out / "threshold_sensitivity_percent.csv")

    pd.DataFrame({"quantity": list(key_numbers), "value": list(key_numbers.values())}).to_csv(
        out / "key_numbers.csv", index=False)

    # every setting, so this run can be repeated exactly
    settings = {k: v for k, v in globals().items() if k.isupper()}
    (out / "summary.txt").write_text(
        "\n".join(summary) + "\n\nSETTINGS\n" + "\n".join(f"{k} = {v!r}" for k, v in settings.items()) + "\n",
        encoding="utf-8")
    print("\n" + "\n".join(summary[6:]))
    print(f"\nAll results in {out.resolve()}")


if __name__ == "__main__":
    main()
