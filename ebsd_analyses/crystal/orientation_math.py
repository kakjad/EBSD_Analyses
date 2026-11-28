"""
Orientation math shared by the analysis packages. Internal: students normally
use ipf, kam, gnd, grains, ... instead of calling these directly.

Conventions (the core columns of file_readers):
- Bunge Euler angles (phi1, PHI, phi2) in radians.
- A rotation matrix g maps SAMPLE directions to CRYSTAL directions:
  v_crystal = g @ v_sample. The crystal direction along a sample axis is
  therefore a COLUMN of g.
- Crystal symmetry acts on the crystal side: g and S @ g describe the same
  orientation for every symmetry rotation S of the crystal.
"""

import numpy as np
from orix.quaternion import symmetry as orix_symmetry

# OIM (.ang) "Symmetry" codes -> orix Laue groups (TSL/EDAX convention)
_TSL_SYMMETRY_TO_LAUE = {
    1: orix_symmetry.Ci,    # triclinic        -1
    2: orix_symmetry.C2h,   # monoclinic       2/m
    22: orix_symmetry.D2h,  # orthorhombic     mmm
    4: orix_symmetry.C4h,   # tetragonal low   4/m
    42: orix_symmetry.D4h,  # tetragonal high  4/mmm
    3: orix_symmetry.S6,    # trigonal low     -3
    32: orix_symmetry.D3d,  # trigonal high    -3m
    6: orix_symmetry.C6h,   # hexagonal low    6/m
    62: orix_symmetry.D6h,  # hexagonal high   6/mmm
    23: orix_symmetry.Th,   # cubic low        m-3
    43: orix_symmetry.Oh,   # cubic high       m-3m
}


def map_shape(scan):
    """(n_rows, n_cols) of a scan read by any reader in file_readers."""
    attrs = scan.attrs
    if "n_rows" in attrs:                      # bruker_bcf
        return int(attrs["n_rows"]), int(attrs["n_cols"])
    if "nrows" in attrs:                       # ang (hexagonal rows are padded to the longer length)
        return int(attrs["nrows"]), max(int(attrs["ncols_odd"]), int(attrs.get("ncols_even", 0)))
    raise ValueError("scan.attrs has no grid size (n_rows/n_cols or nrows/ncols_odd).")


def step_size_um(scan):
    """(x_step, y_step) in µm, always positive (Bruker stores x running negative)."""
    return abs(float(scan.attrs["x_step"])), abs(float(scan.attrs["y_step"]))


def kernel_distance_um(scan, order):
    """Mean distance (µm) from a point to its KAM kernel points `order` steps away: to the
    right (order * x step) and below (order rows down). On a hexagonal grid alternate rows
    are shifted by half a step (scan.attrs["row_offset_um"]), so for an odd order the point
    below is a little further than order * y step (1st neighbours: exactly one step)."""
    x_step, y_step = step_size_um(scan)
    offset = float(scan.attrs.get("row_offset_um", 0.0)) if order % 2 else 0.0
    return 0.5 * (order * x_step + float(np.hypot(order * y_step, offset)))


def laue_group(scan, phase=1):
    """orix Laue group of one phase, from scan.attrs["phases"].

    .bcf phases carry a space group number; .ang phases carry OIM's symmetry code.
    """
    info = scan.attrs["phases"][phase]
    if "space_group_number" in info:
        return orix_symmetry.get_point_group(info["space_group_number"], proper=False).laue
    if "symmetry" in info:
        code = info["symmetry"]
        if code not in _TSL_SYMMETRY_TO_LAUE:
            raise ValueError(f"Unknown OIM symmetry code {code} for phase {phase}.")
        return _TSL_SYMMETRY_TO_LAUE[code]
    raise ValueError(f"Phase {phase} has neither a space group number nor an OIM symmetry code.")


def is_cubic(scan, phase=1):
    """True for cubic m-3m crystals (e.g. Cu, Ni, Al, W, Fe)."""
    return laue_group(scan, phase).name == "m-3m"


def symmetry_operators(scan, phase=1):
    """The crystal's rotational symmetry as an (n, 3, 3) array of rotation matrices.

    For cubic m-3m this is the 24 rotations of the cube.
    """
    return laue_group(scan, phase).proper_subgroup.to_matrix()


def euler_to_matrix(phi1, PHI, phi2):
    """Bunge Euler angles (radians, arrays of equal length) -> (N, 3, 3) matrices g,
    with v_crystal = g @ v_sample."""
    phi1, PHI, phi2 = (np.asarray(a, dtype=np.float64) for a in (phi1, PHI, phi2))
    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(PHI), np.sin(PHI)
    c2, s2 = np.cos(phi2), np.sin(phi2)
    return np.stack([
        np.stack([c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s], axis=-1),
        np.stack([-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s], axis=-1),
        np.stack([s1 * s, -c1 * s, c], axis=-1),
    ], axis=-2)


def matrix_to_euler(g):
    """(N, 3, 3) matrices g -> Bunge Euler angles (phi1, PHI, phi2) in radians, each (N,),
    phi1 and phi2 in [0, 2 pi). The inverse of euler_to_matrix. Where PHI is 0 or 180 deg,
    phi1 and phi2 cannot be told apart; then phi2 = 0 and phi1 carries the whole rotation."""
    g = np.asarray(g, dtype=np.float64)
    PHI = np.arccos(np.clip(g[:, 2, 2], -1.0, 1.0))
    phi1 = np.arctan2(g[:, 2, 0], -g[:, 2, 1])
    phi2 = np.arctan2(g[:, 0, 2], g[:, 1, 2])
    flat = np.abs(np.sin(PHI)) < 1e-6
    phi1[flat] = np.arctan2(g[flat, 0, 1], g[flat, 0, 0])
    phi2[flat] = 0.0
    return np.mod(phi1, 2 * np.pi), PHI, np.mod(phi2, 2 * np.pi)


def scan_matrices(scan):
    """Rotation matrices g of every point of a scan, in map order: (N, 3, 3)."""
    return euler_to_matrix(scan["phi1"].to_numpy(), scan["PHI"].to_numpy(), scan["phi2"].to_numpy())


def disorientation_angles(g1, g2, sym_ops, chunk=200_000):
    """Smallest rotation angle (degrees) turning orientation g1[i] into g2[i],
    over all symmetrically equivalent descriptions of the crystal.

    M = g2 @ g1.T is the rotation between the two crystals; its angle is
    arccos((trace - 1) / 2). Because symmetry acts on the crystal side, the
    smallest angle is found by trying S @ M for every symmetry rotation S.
    """
    g1, g2 = np.asarray(g1), np.asarray(g2)
    S = sym_ops.reshape(len(sym_ops), 9)
    out = np.empty(len(g1))
    for start in range(0, len(g1), chunk):
        a, b = g1[start:start + chunk], g2[start:start + chunk]
        M = b @ np.transpose(a, (0, 2, 1))
        # trace(S @ M) = sum_ij S_ij * M_ji, for every S at once
        traces = np.transpose(M, (0, 2, 1)).reshape(len(M), 9) @ S.T
        cos_angle = np.clip((traces.max(axis=1) - 1.0) / 2.0, -1.0, 1.0)
        out[start:start + chunk] = np.degrees(np.arccos(cos_angle))
    return out


def project_to_rotation(matrices):
    """Nearest proper rotation matrix to each (3, 3) matrix (used to average orientations)."""
    u, _, vt = np.linalg.svd(matrices)
    det = np.linalg.det(u @ vt)
    u[..., :, -1] *= det[..., None]          # flip the last axis where needed so det = +1
    return u @ vt


def burgers_vector_m(lattice_a_angstrom, structure):
    """Burgers vector length in metres for a cubic metal.

    structure: "fcc" (b = a/sqrt(2), e.g. Cu, Ni, Al) or "bcc" (b = a*sqrt(3)/2, e.g. W, Fe).
    """
    factors = {"fcc": 1 / np.sqrt(2), "bcc": np.sqrt(3) / 2}
    if structure not in factors:
        raise ValueError(f'structure must be "fcc" or "bcc", not {structure!r}.')
    return lattice_a_angstrom * 1e-10 * factors[structure]
