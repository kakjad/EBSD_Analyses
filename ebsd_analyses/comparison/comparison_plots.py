"""
Compare several scans (conditions, samples, temperatures) in one figure:
distributions, single numbers as bars, and depth profiles.

The easiest way is compare_scans.py (next to main.py): run main.py on every
scan first, then list main.py's result folders in compare_scans.py. To use
these functions in your own script:

HOW TO USE

    import pandas as pd
    from ebsd_analyses.comparison.comparison_plots import (
        save_distribution_comparison, save_bar_comparison, save_profile_comparison)

    sizes = {label: pd.read_csv(f"results/{folder}/grain_size.csv")
             for label, folder in [("WR", "WR-UNP"), ("Z30", "Z30-UNP"), ("Z60", "Z60-UNP")]}
    save_distribution_comparison({k: (t.ecd_um, t.area_um2) for k, t in sizes.items()},
                                 "grain_size_comparison.png", "Equivalent grain diameter (µm)",
                                 ylabel="Area fraction")
    save_bar_comparison({"WR": 0.41, "Z30": 0.63, "Z60": 0.58}, "kam_comparison.png", "Mean KAM (°)")
    save_profile_comparison({"SP": pd.read_csv("results/WR-SP/depth_profile.csv"),
                             "LP": pd.read_csv("results/WR-LP/depth_profile.csv")},
                            "KAM_deg", "KAM_vs_depth_comparison.png", ylabel="KAM (°)")

WHAT EACH FUNCTION DRAWS
  save_distribution_comparison   for every scan, the fraction of values in each
      bin (shared bins), as markers at the bin centres. A scan given as
      (values, weights) is weighted, e.g. (grain diameter, grain area) gives
      the area fraction; values alone give the number fraction.
  save_bar_comparison   one bar per scan; errors = {label: half-width} or
      {label: (low, high)} adds error bars.
  save_profile_comparison   one depth profile per scan from depth-profile
      tables (depth_profiles package); the 95 % intervals are drawn when the
      table has them.

Colours and markers follow the order of the scans (red o, blue X, green s,
...), in the journal style of ebsd_analyses/crystal/plot_style.py, saved as PNG + TIFF.

NOTES
  - Compare only scans measured and processed the same way (step size,
    indexing limit, KAM order): orientation noise and step size change KAM,
    GND and boundary lengths. See the sensitivity package.
"""

import matplotlib.pyplot as plt
import numpy as np

from ebsd_analyses.crystal.plot_style import journal_style, save_figure, FIGURE_SIZE, COLOURS, MARKERS


def _style(k):
    return dict(color=COLOURS[k % len(COLOURS)], marker=MARKERS[k % len(MARKERS)], markeredgecolor="black")


def save_distribution_comparison(datasets, out_path, xlabel, bins=20, value_range=None, ylabel=None,
                                 join_points=True):
    """datasets = {label: values} or {label: (values, weights)}; one marker series per scan."""
    arrays = {}
    for label, data in datasets.items():
        values, weights = (data if isinstance(data, tuple) else (data, None))
        values = np.asarray(values, dtype=np.float64)
        weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=np.float64)
        ok = np.isfinite(values) & np.isfinite(weights)
        if not ok.any():
            raise ValueError(f"No finite values for {label!r}.")
        arrays[label] = (values[ok], weights[ok])
    if value_range is None:
        value_range = (min(v.min() for v, _ in arrays.values()), max(v.max() for v, _ in arrays.values()))
    edges = np.linspace(value_range[0], value_range[1], bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weighted = any(isinstance(d, tuple) for d in datasets.values())
    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        for k, (label, (values, weights)) in enumerate(arrays.items()):
            counts, _ = np.histogram(values, bins=edges, weights=weights)
            ax.plot(centres, counts / weights.sum(), linestyle="-" if join_points else "none",
                    linewidth=1.0, label=label, **_style(k))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel or ("Weighted fraction" if weighted else "Number fraction"))
        ax.set_ylim(bottom=0)
        ax.legend(loc="best")
        return save_figure(fig, out_path)


def save_bar_comparison(values, out_path, ylabel, errors=None):
    """values = {label: number}; errors = {label: half-width} or {label: (low, high)} (optional)."""
    skipped = [k for k, v in values.items() if not np.isfinite(v)]
    if skipped:
        print(f"  bar chart '{ylabel}': no bar for {skipped} (value is not a finite number)")
    labels = [k for k in values if k not in skipped]
    if not labels:
        return None
    heights = np.array([values[k] for k in labels], dtype=np.float64)
    yerr = None
    if errors is not None:
        low, high = [], []
        for k, h in zip(labels, heights):
            e = errors.get(k, 0.0)
            lo, hi = (h - e[0], e[1] - h) if isinstance(e, (tuple, list)) else (e, e)
            low.append(lo)
            high.append(hi)
        yerr = np.vstack([low, high])
    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.bar(range(len(labels)), heights, color=[COLOURS[k % len(COLOURS)] for k in range(len(labels))],
               edgecolor="black", linewidth=1.5, alpha=0.9, yerr=yerr,
               error_kw=dict(ecolor="black", elinewidth=2, capsize=2))
        ax.set_xticks(range(len(labels)), labels)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_ylabel(ylabel)
        if heights.min() >= 0:
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="black", linewidth=1.0)
        return save_figure(fig, out_path)


def save_profile_comparison(tables, column, out_path, ylabel=None, max_depth_um=None, log_scale=False):
    """tables = {label: depth-profile table}; column = e.g. "KAM_deg" or "sigma3_fraction_of_HAGB"."""
    with journal_style():
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        for k, (label, table) in enumerate(tables.items()):
            if column not in table:
                raise ValueError(f"{label!r}: the table has no column {column!r}.")
            rows = table if max_depth_um is None else table[table["depth_mid_um"] <= max_depth_um]
            y = rows[column].to_numpy(dtype=np.float64)
            yerr = None
            if f"{column}_ci_low" in rows:
                yerr = np.vstack([y - rows[f"{column}_ci_low"].to_numpy(), rows[f"{column}_ci_high"].to_numpy() - y])
            ax.errorbar(rows["depth_mid_um"], y, yerr=yerr, linestyle="-", linewidth=1.0, ecolor="black",
                        elinewidth=1.0, label=label, **_style(k))
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("Depth below surface (µm)")
        ax.set_ylabel(ylabel or column)
        ax.set_xlim(left=0)
        ax.legend(loc="best")
        return save_figure(fig, out_path)
