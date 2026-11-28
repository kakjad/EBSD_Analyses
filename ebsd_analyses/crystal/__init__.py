"""
crystal: shared building blocks for the analysis packages (ipf, kam, gnd).

Nothing here reads files or draws figures. These functions take a scan table
from file_readers (its core columns and scan.attrs) and do the crystallography
that several analyses need. Students normally do not call them directly;
ipf, kam and gnd use them.

    from ebsd_analyses.crystal.orientation_math import (
        map_shape,              # (n_rows, n_cols) of a scan
        laue_group,             # the crystal's symmetry, from scan.attrs["phases"]
        symmetry_operators,     # that symmetry as rotation matrices
        euler_to_matrix,        # Bunge Euler angles -> rotation matrices
        disorientation_angles,  # smallest angle between two orientations, using the symmetry
        burgers_vector_m,       # Burgers vector length for fcc / bcc metals
    )
"""
