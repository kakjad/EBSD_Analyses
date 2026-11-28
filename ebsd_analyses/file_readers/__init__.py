"""
file_readers: open EBSD/TKD orientation maps from different vendors' files.

    from ebsd_analyses.file_readers.ang import read_ang            # EDAX/TSL OIM .ang (ASTAR PED .ang: use TEM_Analyses)
    from ebsd_analyses.file_readers.bruker_bcf import read_bcf     # Bruker Esprit .bcf
    from ebsd_analyses.file_readers.h5 import read_h5              # Bruker .h5/.hdf5 and EDAX .edaxh5 (HDF5)

Every reader returns a pandas DataFrame, one row per map point, in map order
(row by row), with:

CORE COLUMNS - the same names, units and meaning in every reader.
Analysis code (IPF, KAM, GND, main.py) should only use these:
    phi1, PHI, phi2   Bunge Euler angles, in RADIANS
    x, y              position in MICRONS, in each vendor's own convention
                      (the frame its Euler angles refer to; e.g. Bruker x runs negative)
    phase             1 = first phase in scan.attrs["phases"], 2 = second, ...; 0 = none
    indexed           True/False: is this point reliable? Each reader applies its own
                      vendor's rule (EDAX: CI >= min_ci; Bruker: Esprit's band/MAD limits).
                      Only a label: no points are removed.

VENDOR EXTRAS - kept exactly as the vendor stores them, with the vendor's names
and scales (EDAX: IQ, CI, SEM, fit; Bruker: pattern_quality, bands, mad).
Their meaning and scale are explained at the top of each reader's file.
Quality columns of different vendors are NOT interchangeable.

scan.attrs - details about the scan: grid size, step sizes, phases, limits used,
source file, format.

CRITICAL
1. Each reader converts its vendor's storage into the core columns (units, the
   .bcf inverse rotation, phase numbering). Do conversions in the reader, never
   in analysis code.
2. Reference frames differ between vendors: the same three Euler numbers can mean
   different physical orientations. Check before comparing scans from different
   instruments, and before direction-dependent analyses (GND).
"""