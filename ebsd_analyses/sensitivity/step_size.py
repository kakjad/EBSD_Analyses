"""
How do KAM and GND change with the step size? Real dislocation content and
orientation noise behave differently, so this tells them apart.

HOW TO USE (in main.py)

    from ebsd_analyses.sensitivity.step_size import step_size_table, save_step_size_plot, coarsen_scan

    table = step_size_table(scan, structure="fcc", factors=(1, 2, 3, 4))
    table.to_csv("step_size.csv", index=False)
    save_step_size_plot(table, "GND_vs_step.png")
    coarse = coarsen_scan(scan, 2)          # a copy at twice the step, for any analysis

WHAT IT CALCULATES
  coarsen_scan keeps every factor-th row and column, so the step becomes
  factor times larger. (On a hexagonal grid the result is a slightly sheared
  grid for odd factors; the kernel distance accounts for the shift.) Every kept point keeps its own measured orientation,
  so this is what a coarser scan with the same pattern settings would give.
  step_size_table: for each factor, the step, the number of points, and the
  mean and median KAM and GND (same kernel order and boundary limit).

HOW TO READ IT
  GND from KAM is 2 * KAM / (b * u), with u = order * step (the kernel distance).
  - Pure noise gives about the same KAM at any step, so its GND falls as
    1 / step (the dotted line in the plot).
  - A real, smooth lattice curvature gives a KAM that grows with the step,
    so its GND stays about constant (until the step approaches the
    dislocation-cell or grain size).
  A GND that falls like 1 / step is noise-dominated; one that stays flat is
  real. See Jiang, Britton & Wilkinson, Ultramicroscopy 125 (2013) 1.

NOTES
  - The coarsest steps have few points per grain; check n_points.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ebsd_analyses.crystal.orientation_math import burgers_vector_m, kernel_distance_um, map_shape, step_size_um
from ebsd_analyses.crystal.plot_style import journal_style, save_figure, FIGURE_SIZE, COLOURS
from ebsd_analyses.kam.kam_map import kam_map


def coarsen_scan(scan, factor):
    """A copy of the scan with every factor-th row and column (step x factor)."""
    if factor == 1:
        out = scan.copy()
        out.attrs = dict(scan.attrs)
        return out
    n_rows, n_cols = map_shape(scan)
    rows, cols = np.arange(0, n_rows, factor), np.arange(0, n_cols, factor)
    keep = (rows[:, None] * n_cols + cols[None, :]).ravel()
    out = scan.iloc[keep].reset_index(drop=True)
    attrs = dict(scan.attrs)
    attrs["x_step"] = scan.attrs["x_step"] * factor
    attrs["y_step"] = scan.attrs["y_step"] * factor
    if "n_rows" in attrs:                                  # bruker_bcf
        attrs["n_rows"], attrs["n_cols"] = len(rows), len(cols)
    if "nrows" in attrs:                                   # ang
        attrs["nrows"], attrs["ncols_odd"], attrs["ncols_even"] = len(rows), len(cols), len(cols)
    if attrs.get("row_offset_um"):                         # hexagonal: rows k*factor apart keep the
        attrs["row_offset_um"] = attrs["row_offset_um"] if factor % 2 else 0.0   # half-step shift only if odd
    out.attrs = attrs
    return out


def step_size_table(scan, structure, factors=(1, 2, 3, 4), order=1, max_angle_deg=5.0, phase=1):
    """Mean and median KAM and GND at each coarsening factor; see the top of this file."""
    b = burgers_vector_m(scan.attrs["phases"][phase]["lattice_constants"][0], structure)
    rows = []
    for factor in factors:
        coarse = coarsen_scan(scan, factor)
        step = 0.5 * sum(step_size_um(coarse))
        kam = kam_map(coarse, order, max_angle_deg, phase)
        gnd = 2 * np.radians(kam) / (b * kernel_distance_um(coarse, order) * 1e-6)
        rows.append({"factor": factor, "step_um": step, "n_points": len(coarse),
                     "KAM_mean_deg": float(np.nanmean(kam)), "KAM_median_deg": float(np.nanmedian(kam)),
                     "GND_mean_m-2": float(np.nanmean(gnd)), "GND_median_m-2": float(np.nanmedian(gnd))})
    table = pd.DataFrame(rows)
    table["order"] = order
    return table


def save_step_size_plot(table, out_path):
    """Save mean GND vs step size (log-log), with the 1/step line that pure noise would follow."""
    step, gnd = table["step_um"].to_numpy(), table["GND_mean_m-2"].to_numpy()
    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.plot(step, gnd, "o-", color=COLOURS[0], markeredgecolor="black", label="measured")
        ax.plot(step, gnd[0] * step[0] / step, ":", color="black", label="pure noise (1/step)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Step size (µm)")
        ax.set_ylabel("Mean GND density (m$^{-2}$)")
        ax.legend(loc="best")
        return save_figure(fig, out_path)
