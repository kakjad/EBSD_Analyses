"""
EBSD_Analyses: compare several scans that main.py has already analysed, e.g.
conditions (wrought vs additively manufactured, peened vs unpeened) or a
temperature series, in one figure per quantity.

HOW TO USE
  1. Run main.py on every scan, with the SAME settings (step size, MIN_CI,
     KAM_ORDER, ...). Each run makes a folder results/<scan name>/.
  2. In SETTINGS below, list those folders with the label each scan should
     get on the plots, in the order you want them (colours and markers follow
     that order).
  3. Set the switches and run this file (in PyCharm: right-click -> Run
     'compare_scans').
  Figures (PNG + TIFF) and a table of the key numbers go to COMPARISON_DIR.

What it needs from each folder (main.py writes these when the matching
switch is on): key_numbers.csv (always), grain_size.csv (MAKE_GRAIN_SIZE),
recrystallization.csv (MAKE_RECRYSTALLIZATION_MAP), depth_profile.csv and
boundaries_vs_depth.csv (MAKE_DEPTH_PROFILES). Missing files are skipped with
a message.
"""

from pathlib import Path

# ==============================================================================
# SETTINGS
# ==============================================================================
SCANS = {                                  # label on the plots: folder that main.py wrote
    "Scan A": Path(r"results\scan_A"),
    "Scan B": Path(r"results\scan_B"),
}
COMPARISON_DIR = Path(r"results\comparison")

EXCLUDE_EDGE_GRAINS = True                 # grain size: leave out grains cut by the map edge
GRAIN_SIZE_BINS = 20
MAX_DEPTH_UM = None                        # depth profiles: deepest depth shown, or None for all

# ==============================================================================
# WHICH COMPARISONS TO MAKE (True = make, False = skip)
# ==============================================================================
COMPARE_KEY_NUMBERS = True                 # table + bar chart of every key number (key_numbers.csv)
COMPARE_GRAIN_SIZE = True                  # area-weighted grain diameter distributions
COMPARE_GOS = True                         # grain orientation spread distributions
COMPARE_DEPTH_PROFILES = True              # KAM, GND, indexed fraction, Sigma-3 fraction vs depth

# ==============================================================================
# The comparison (no need to edit below this line)
# ==============================================================================
import re

import pandas as pd

from ebsd_analyses.comparison.comparison_plots import save_bar_comparison, save_distribution_comparison, save_profile_comparison


def read_from_each(file_name):
    """{label: table} for every scan folder that has file_name; prints which are missing."""
    tables = {}
    for label, folder in SCANS.items():
        path = Path(folder) / file_name
        if path.exists():
            tables[label] = pd.read_csv(path)
        else:
            print(f"  {label}: no {file_name} in {folder} (switch on the matching analysis in main.py)")
    return tables


def file_safe(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def main():
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    for label, folder in SCANS.items():
        if not Path(folder).is_dir():
            raise FileNotFoundError(f"{label}: folder {folder} not found. Run main.py on that scan first, "
                                    "or correct SCANS at the top of compare_scans.py.")

    def saved(path):
        print(f"  saved {path}")

    if COMPARE_KEY_NUMBERS:
        tables = read_from_each("key_numbers.csv")
        if tables:
            numbers = pd.DataFrame({label: t.set_index("quantity")["value"] for label, t in tables.items()})
            numbers.to_csv(COMPARISON_DIR / "key_numbers.csv")
            saved(COMPARISON_DIR / "key_numbers.csv")
            for quantity, row in numbers.iterrows():
                row = row.dropna()
                if len(row) >= 2:
                    path = save_bar_comparison(row.to_dict(), COMPARISON_DIR / f"bar_{file_safe(quantity)}.png", quantity)
                    if path is not None:
                        saved(path)

    if COMPARE_GRAIN_SIZE:
        tables = read_from_each("grain_size.csv")
        if tables:
            use = {k: t[~t["touches_edge"]] if EXCLUDE_EDGE_GRAINS else t for k, t in tables.items()}
            saved(save_distribution_comparison({k: (t["ecd_um"], t["area_um2"]) for k, t in use.items()},
                                               COMPARISON_DIR / "grain_size_area_fraction.png",
                                               "Equivalent grain diameter (µm)", bins=GRAIN_SIZE_BINS,
                                               ylabel="Area fraction"))
            saved(save_distribution_comparison({k: t["ecd_um"] for k, t in use.items()},
                                               COMPARISON_DIR / "grain_size_number_fraction.png",
                                               "Equivalent grain diameter (µm)", bins=GRAIN_SIZE_BINS,
                                               ylabel="Number fraction"))

    if COMPARE_GOS:
        tables = read_from_each("recrystallization.csv")
        if tables:
            saved(save_distribution_comparison({k: t["gos_deg"] for k, t in tables.items()},
                                               COMPARISON_DIR / "GOS_number_fraction.png",
                                               "Grain orientation spread (°)", ylabel="Number fraction"))

    if COMPARE_DEPTH_PROFILES:
        tables = read_from_each("depth_profile.csv")
        for column, label in [("KAM_deg", "KAM (°)"), ("GND_m-2", "GND density (m$^{-2}$)"),
                              ("GROD_deg", "GROD (°)"), ("indexed_fraction", "Indexed fraction")]:
            have = {k: t for k, t in tables.items() if column in t}
            if len(have) >= 1:
                saved(save_profile_comparison(have, column, COMPARISON_DIR / f"{file_safe(column)}_vs_depth.png",
                                              ylabel=label, max_depth_um=MAX_DEPTH_UM))
        tables = read_from_each("boundaries_vs_depth.csv")
        for column, label in [("sigma3_fraction_of_HAGB", "Σ3 fraction of HAGB length"),
                              ("LAGB_per_um", "LAGB length per area (µm$^{-1}$)"),
                              ("intercept_um", "Mean linear intercept (µm)")]:
            if tables:
                saved(save_profile_comparison(tables, column, COMPARISON_DIR / f"{file_safe(column)}_vs_depth.png",
                                              ylabel=label, max_depth_um=MAX_DEPTH_UM))

    print(f"\nAll comparison figures in {COMPARISON_DIR.resolve()}")


if __name__ == "__main__":
    main()
