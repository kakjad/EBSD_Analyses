"""
How much of the measured KAM (and GND) could be orientation noise?

HOW TO USE (in main.py)

    from ebsd_analyses.sensitivity.orientation_noise import noise_floor_table, add_orientation_noise

    table = noise_floor_table(scan, order=1, structure="fcc")
    table.to_csv("noise_floor.csv", index=False)
    print(table)
    noisy = add_orientation_noise(scan, max_angle_deg=0.5)   # a copy with extra noise, for any analysis

WHAT IT CALCULATES
  add_orientation_noise: a copy of the scan in which every orientation is
    turned by its own random small rotation: the axis points in a random
    direction (uniform over all directions), the angle is uniform between
    -max_angle_deg and +max_angle_deg.
  noise_floor_table: a synthetic scan with the same grid and the same indexed
    points, in which every point has ONE orientation plus random noise of
    amplitude delta (default 0.1, 0.25, 0.5, 1, 2 deg). Its KAM is pure noise.
    One row per delta: the pure-noise mean KAM (and GND, if structure is
    given), next to the measured scan's mean KAM (same order and limit).
    noise_equivalent_deg (same value in every row): the delta at which the
    pure-noise KAM equals the measured mean KAM. If ALL of the measured KAM
    were noise, the noise would be this large ("inf": larger than the
    largest delta tried). Typical EBSD orientation noise
    is 0.1-0.5 deg (Wright, Nowell & Field, Microsc. Microanal. 17 (2011)
    316); if the real noise of your set-up is clearly smaller than
    noise_equivalent_deg, most of the measured KAM is real misorientation.

NOTES
  - The test map has no real misorientation at all, so its KAM is the floor
    that noise alone produces with this grid, step, kernel and indexed
    pattern. An undeformed region of the real scan, if there is one, is the
    better measure of the real noise.
  - The noise model (uniform angle, random axis) is a simple choice; real
    noise depends on the pattern quality and the indexing method.
"""

import numpy as np
import pandas as pd

from ebsd_analyses.crystal.orientation_math import (
    burgers_vector_m, euler_to_matrix, kernel_distance_um, matrix_to_euler, scan_matrices)
from ebsd_analyses.kam.kam_map import kam_map

DEFAULT_DELTAS_DEG = (0.1, 0.25, 0.5, 1.0, 2.0)


def random_small_rotations(n, max_angle_deg, rng):
    """n rotation matrices: random axis (uniform on the sphere), angle uniform in [-max, +max]."""
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.radians(rng.uniform(-max_angle_deg, max_angle_deg, n))
    k = np.zeros((n, 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = axis[:, 2], -axis[:, 1], axis[:, 0]
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)                    # Rodrigues' rotation formula


def add_orientation_noise(scan, max_angle_deg, seed=0):
    """A copy of the scan with every orientation turned by a random small rotation."""
    rng = np.random.default_rng(seed)
    g = scan_matrices(scan)
    noisy = random_small_rotations(len(g), max_angle_deg, rng) @ g
    out = scan.copy()
    out.attrs = dict(scan.attrs)
    out["phi1"], out["PHI"], out["phi2"] = matrix_to_euler(noisy)
    return out


def noise_floor_table(scan, order=1, max_angle_deg=5.0, structure=None, deltas_deg=DEFAULT_DELTAS_DEG,
                      phase=1, seed=0):
    """Pure-noise KAM (and GND) for each noise amplitude, next to the measured KAM; see the top of this file."""
    measured = float(np.nanmean(kam_map(scan, order, max_angle_deg, phase)))
    single = euler_to_matrix(*np.radians([[30.0], [40.0], [50.0]]))          # one arbitrary orientation
    synthetic = scan.copy()
    synthetic.attrs = dict(scan.attrs)
    synthetic["phi1"], synthetic["PHI"], synthetic["phi2"] = matrix_to_euler(np.repeat(single, len(scan), axis=0))
    rows = []
    for k, delta in enumerate(deltas_deg):
        noisy = add_orientation_noise(synthetic, delta, seed=seed + k)
        noise_kam = float(np.nanmean(kam_map(noisy, order, max_angle_deg, phase)))
        row = {"noise_amplitude_deg": delta, "noise_KAM_mean_deg": noise_kam, "measured_KAM_mean_deg": measured}
        if structure is not None:
            b = burgers_vector_m(scan.attrs["phases"][phase]["lattice_constants"][0], structure)
            u = kernel_distance_um(scan, order) * 1e-6
            row["noise_GND_mean_m-2"] = 2 * np.radians(noise_kam) / (b * u)
            row["measured_GND_mean_m-2"] = 2 * np.radians(measured) / (b * u)
        rows.append(row)
    table = pd.DataFrame(rows)
    noise = table["noise_KAM_mean_deg"].to_numpy()
    if measured > noise.max():
        table["noise_equivalent_deg"] = np.inf          # more than the largest delta tried
    else:
        # pure noise of amplitude 0 gives KAM 0, so the curve starts at (0, 0)
        table["noise_equivalent_deg"] = float(np.interp(measured, np.r_[0.0, noise],
                                                        np.r_[0.0, table["noise_amplitude_deg"].to_numpy()]))
    table["order"] = order
    return table
