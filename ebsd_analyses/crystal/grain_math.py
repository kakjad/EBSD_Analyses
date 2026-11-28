"""
Grain math shared by the grain-based packages (grains, grain_size, grain_shape,
gos, gam, grod, recrystallization, grain_averages, lattice_rotation). Internal.

A grain is a connected region of indexed points in which every neighbour pair
is misoriented by less than a threshold (15 deg by default, the usual
high-angle boundary limit). Sigma-3 twins (60 deg) therefore count as separate
grains. Regions smaller than min_points are not counted as grains.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ebsd_analyses.crystal.orientation_math import (
    map_shape, scan_matrices, symmetry_operators, disorientation_angles, project_to_rotation,
)

DEFAULT_THRESHOLD_DEG = 15.0
DEFAULT_MIN_POINTS = 10


def neighbour_pairs(n_rows, n_cols):
    """Flat indices (a, b) of every horizontal and vertical neighbour pair."""
    index = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    a = np.concatenate([index[:, :-1].ravel(), index[:-1, :].ravel()])
    b = np.concatenate([index[:, 1:].ravel(), index[1:, :].ravel()])
    return a, b


def neighbour_misorientations(scan, phase=1):
    """Misorientation (deg) of every neighbour pair; NaN where either point is not usable.

    Returns (a, b, angles) with a, b flat point indices.
    """
    n_rows, n_cols = map_shape(scan)
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    g = scan_matrices(scan)
    a, b = neighbour_pairs(n_rows, n_cols)
    both = usable[a] & usable[b]
    angles = np.full(len(a), np.nan)
    angles[both] = disorientation_angles(g[a[both]], g[b[both]], symmetry_operators(scan, phase))
    return a, b, angles


def segment_grains(scan, threshold_deg=DEFAULT_THRESHOLD_DEG, min_points=DEFAULT_MIN_POINTS, phase=1):
    """Grain number of every point as an (n_rows, n_cols) map: 1, 2, 3, ...; 0 = no grain."""
    n_rows, n_cols = map_shape(scan)
    n = n_rows * n_cols
    usable = (scan["indexed"] & (scan["phase"] == phase)).to_numpy()
    a, b, angles = neighbour_misorientations(scan, phase)
    joined = np.isfinite(angles) & (angles < threshold_deg)

    graph = coo_matrix((np.ones(joined.sum()), (a[joined], b[joined])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)

    sizes = np.bincount(labels)
    keep = usable & (sizes[labels] >= min_points)
    kept_labels = np.unique(labels[keep])
    grain_ids = np.zeros(n, dtype=np.int64)
    grain_ids[keep] = np.searchsorted(kept_labels, labels[keep]) + 1
    return grain_ids.reshape(n_rows, n_cols)


def get_grain_ids(scan, grain_ids=None, threshold_deg=DEFAULT_THRESHOLD_DEG,
                  min_points=DEFAULT_MIN_POINTS, phase=1):
    """Use the grain map passed in, or segment the scan if none was given."""
    if grain_ids is not None:
        return np.asarray(grain_ids)
    return segment_grains(scan, threshold_deg, min_points, phase)


def grain_mean_orientations(scan, grain_ids, phase=1, iterations=2):
    """Mean orientation of every grain as (n_grains, 3, 3) matrices; row k = grain k + 1.

    Each point is first turned into the symmetric equivalent closest to the
    grain's reference orientation, then the matrices are averaged and turned
    back into the nearest rotation. Repeated `iterations` times, starting from
    the first point of each grain.
    """
    ids = np.asarray(grain_ids).ravel()
    points = np.flatnonzero(ids > 0)
    gid = ids[points] - 1
    n_grains = int(ids.max())
    g = scan_matrices(scan)[points]
    sym = symmetry_operators(scan, phase)
    S9 = sym.reshape(len(sym), 9)

    # start from the first point of each grain; grain numbers with no points (gaps) keep the identity
    present, first = np.unique(gid, return_index=True)
    reference = np.tile(np.eye(3), (n_grains, 1, 1))
    reference[present] = g[first]
    for _ in range(iterations):
        M = g @ np.transpose(reference[gid], (0, 2, 1))
        best = (np.transpose(M, (0, 2, 1)).reshape(len(M), 9) @ S9.T).argmax(axis=1)
        aligned = (sym[best] @ g).reshape(len(g), 9)
        sums = np.stack([np.bincount(gid, weights=aligned[:, k], minlength=n_grains) for k in range(9)], axis=1)
        reference = project_to_rotation(sums.reshape(n_grains, 3, 3))
    return reference


def per_grain_mean(values, grain_ids):
    """Average of a per-point map over each grain, ignoring NaN.

    Returns (per_grain, as_map): per_grain[k] belongs to grain k + 1;
    as_map paints every point with its grain's average (NaN outside grains).
    """
    ids = np.asarray(grain_ids).ravel()
    v = np.asarray(values, dtype=np.float64).ravel()
    n_grains = int(ids.max())
    ok = (ids > 0) & np.isfinite(v)
    total = np.bincount(ids[ok] - 1, weights=v[ok], minlength=n_grains)
    count = np.bincount(ids[ok] - 1, minlength=n_grains)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_grain = np.where(count > 0, total / count, np.nan)
    as_map = np.full(ids.shape, np.nan)
    as_map[ids > 0] = per_grain[ids[ids > 0] - 1]
    return per_grain, as_map.reshape(np.asarray(grain_ids).shape)
