"""
Reader for EBSD maps stored in HDF5 files: Bruker Esprit HDF5 exports (.h5,
.hdf5) and EDAX APEX projects (.edaxh5).

HOW TO USE (in main.py; needs the package h5py)

    from pathlib import Path

    from ebsd_analyses.file_readers.h5 import read_h5, list_h5_maps

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")

    print(list_h5_maps(DATA_DIR / "my_project.edaxh5"))    # the maps inside the file
    scan = read_h5(DATA_DIR / "my_project.edaxh5", map_name="Sample/Area 7/OIM Map 1")
    scan = read_h5(DATA_DIR / "my_scan.hdf5")              # a file with one map needs no map_name

WHAT IS INSIDE THESE FILES
  HDF5 is a container: a folder tree of named arrays ("datasets") inside one
  file. Each vendor arranges its tree differently, so read_h5 first looks at
  the tree to decide whose file it is:
  - Bruker: a top-level "Manufacturer" entry reading "Bruker Nano", and one
    group per scan ("Scan 1", ...), each with EBSD/Header and EBSD/Data.
  - EDAX APEX (.edaxh5): a whole project: sample / area / map groups, each
    map with Sample (grid), EBSD/ANG/HEADER (phases) and EBSD/ANG/DATA/DATA
    (one record per point). One file can hold many maps; list_h5_maps shows
    them and map_name picks one.
  Other HDF5 files (Oxford .h5oina, EMsoft master patterns, ...) are refused
  with a message saying what the file seems to be.

COLUMNS (the same core columns as every reader; see ebsd_analyses/file_readers/__init__.py)
  phi1, PHI, phi2, x, y, phase, indexed
  Bruker extras, named as in ebsd_analyses/file_readers/bruker_bcf.py so both readers give
  the same table for the same scan:
    pattern_quality (Esprit "RadonQuality"), bands ("NIndexedBands"),
    mad ("MAD", degrees), plus radon_band_count, detector_distance ("DD"),
    pattern_center_x, pattern_center_y ("PCX", "PCY"), x_sample, y_sample,
    z_sample (Esprit's own positions, which include an offset) and
    esprit_phase ("Phase": the phase AFTER Esprit's band/MAD limits, 0 where
    they reject the point).
  EDAX extras, named as in an .ang file: IQ, CI, SEM, fit, PRIAS Bottom Strip,
    PRIAS Center Square, PRIAS Top Strip, Valid, Custom.

HOW EACH FORMAT IS CONVERTED (checked point by point against your files)
  Bruker: Euler angles are stored in degrees, as Bunge angles that need no
    further conversion (unlike the inside of a .bcf). Points are stored in
    measurement order and placed on the map by their beam row and column
    ("Y BEAM", "X BEAM"). phase = "MADPhase" (the best solution's phase,
    0 = none), indexed = Esprit's rule with the limits in the file's header
    (MinIndexedBands, MADMax). x = -column * step, y = row * step, as in the
    .bcf reader (Esprit's x runs negative).
    Checked: Preload.hdf5 against Preload-30KV-6.4NA-WD-7mm.bcf read with
    read_bcf: largest orientation difference 0.00002 deg; the same 299,433
    indexed points; identical pattern quality, bands and MAD.
  EDAX: each point stores its orientation as a 3 x 3 rotation matrix
    ("Orientations", sample -> crystal, row by row); it is turned into Bunge
    Euler angles. Points are stored row by row, as in an .ang. Phase numbers
    follow OIM's rule (see ebsd_analyses/file_readers/ang.py); points without a solution
    (CI = -1) get phase 0, as in OIM's .ang export. indexed = CI >= min_ci.
    Hexagonal maps store every row at full length; the extra slot at the end
    of each shorter row is emptied, exactly as read_ang pads it, so both
    readers give the same table. x, y are not stored; they are computed from
    the grid (alternate hexagonal rows shifted by half a step), as in an .ang.
    Checked: W 100 tungsten.edaxh5 maps against the .ang files exported from
    them: (100) E1 (square grid): orientations within 0.0003 deg, IQ, CI,
    SEM, fit identical; (301) C22 (hexagonal grid): every real point identical.

NOTES / LIMITATIONS
  - Only the per-point results are read, not the stored diffraction patterns
    (Bruker "RawPatterns"), so even multi-GB files load quickly.
  - Older EDAX .h5 files (OIM's H5EBSD layout) and Oxford .h5oina files are
    not read yet: no example file was available to check them against.
"""

import h5py
import numpy as np
import pandas as pd

from ebsd_analyses.crystal.orientation_math import matrix_to_euler
from ebsd_analyses.file_readers.ang import oim_phase_numbers

_EDAX_EXTRAS = {"IQ": "IQ", "CI": "CI", "SEM Signal": "SEM", "Fit": "fit", "PRIAS Bottom Strip": "PRIAS Bottom Strip",
                "PRIAS Center Square": "PRIAS Center Square", "PRIAS Top Strip": "PRIAS Top Strip",
                "Valid": "Valid", "Custom": "Custom"}
_BRUKER_EXTRAS = {"RadonQuality": "pattern_quality", "NIndexedBands": "bands", "MAD": "mad",
                  "RadonBandCount": "radon_band_count", "DD": "detector_distance", "PCX": "pattern_center_x",
                  "PCY": "pattern_center_y", "X SAMPLE": "x_sample", "Y SAMPLE": "y_sample",
                  "Z SAMPLE": "z_sample", "Phase": "esprit_phase"}


def _text(value):
    """HDF5 strings come back as bytes, numpy bytes or 1-element arrays; return plain text."""
    value = np.asarray(value).ravel()[0] if np.ndim(value) else value
    return value.decode("latin-1") if isinstance(value, (bytes, np.bytes_)) else str(value)


def _number(dataset):
    return np.asarray(dataset[()]).ravel()[0].item()


def _vendor(f):
    """'bruker', 'edax', or a ValueError saying what the file seems to be."""
    if "Manufacturer" in f and "Bruker" in _text(f["Manufacturer"][()]):
        return "bruker"
    edax = []
    f.visititems(lambda name, obj: edax.append(name) if isinstance(obj, h5py.Group) and "EBSD/ANG/DATA/DATA" in obj else None)
    if edax:
        return "edax"
    names = set(f.keys())
    if "Manufacturer" in f:
        raise ValueError(f"HDF5 file from {_text(f['Manufacturer'][()])!r}: not supported yet (only Bruker and EDAX APEX).")
    if {"EMData", "EMheader"} & names:
        raise ValueError("This is an EMsoft file (e.g. master patterns), not an EBSD map.")
    raise ValueError(f"Not a recognised EBSD HDF5 file (top-level entries: {sorted(names)[:10]}).")


def list_h5_maps(file_path):
    """Names of the EBSD maps inside an HDF5 file (pass one of them to read_h5 as map_name)."""
    with h5py.File(file_path, "r") as f:
        vendor = _vendor(f)
        if vendor == "bruker":
            return [name for name in f if isinstance(f[name], h5py.Group) and "EBSD/Data" in f[name]]
        maps = []
        f.visititems(lambda name, obj: maps.append(name)
                     if isinstance(obj, h5py.Group) and "EBSD/ANG/DATA/DATA" in obj else None)
        return maps


def _pick_map(file_path, maps, map_name):
    if map_name is None:
        if len(maps) == 1:
            return maps[0]
        raise ValueError(f"{file_path} holds {len(maps)} maps; choose one with map_name=...:\n  "
                         + "\n  ".join(maps))
    if map_name not in maps:
        raise ValueError(f"No map {map_name!r} in {file_path}. The maps are:\n  " + "\n  ".join(maps))
    return map_name


def _read_bruker(f, map_name):
    header, data = f[map_name]["EBSD/Header"], f[map_name]["EBSD/Data"]
    n_rows, n_cols = int(_number(header["NROWS"])), int(_number(header["NCOLS"]))
    x_step, y_step = float(_number(header["XSTEP"])), float(_number(header["YSTEP"]))
    row, col = data["Y BEAM"][()].astype(np.int64), data["X BEAM"][()].astype(np.int64)
    first_row, first_col = int(row.min()), int(col.min())
    row, col = row - first_row, col - first_col
    if row.max() >= n_rows or col.max() >= n_cols:
        raise ValueError(f"Beam positions run beyond the header's {n_rows} x {n_cols} grid.")
    place = row * n_cols + col
    if len(np.unique(place)) != len(place):
        raise ValueError("Two points share one map position; the file's beam positions are not a grid.")

    n = n_rows * n_cols
    scan = pd.DataFrame(index=np.arange(n))

    def column(values, empty=np.nan, dtype=np.float64):
        out = np.full(n, empty, dtype=dtype)
        out[place] = values
        return out

    radians = {k: np.radians(data[k][()].astype(np.float64)) for k in ("phi1", "PHI", "phi2")}
    for k in ("phi1", "PHI", "phi2"):
        scan[k] = column(radians[k])
    rows, cols = np.divmod(np.arange(n), n_cols)
    scan["x"] = -cols * x_step                  # Esprit convention, as in the .bcf reader
    scan["y"] = rows * y_step
    scan["phase"] = column(data["MADPhase"][()], empty=0, dtype=np.int64)
    for vendor_name, name in _BRUKER_EXTRAS.items():
        if vendor_name in data:
            scan[name] = column(data[vendor_name][()])
    min_bands, max_mad = int(_number(header["MinIndexedBands"])), float(_number(header["MADMax"]))
    scan["indexed"] = (scan["phase"] > 0) & (scan["bands"] >= min_bands) & (scan["mad"] <= max_mad)

    phases = {}
    for number in sorted(header["Phases"], key=int):
        p = header["Phases"][number]
        phases[int(number)] = {"name": _text(p["Name"][()]), "space_group": _text(p["SpaceGroup"][()]),
                               "space_group_number": int(_number(p["IT"])),
                               "lattice_constants": [float(v) for v in p["LatticeConstants"][()]]}
    scan.attrs.update(n_rows=n_rows, n_cols=n_cols, first_row=first_row, first_col=first_col,
                      x_step=x_step, y_step=y_step, min_bands=min_bands, max_mad=max_mad, phases=phases,
                      format="Bruker Esprit HDF5")
    return scan


def _read_edax(f, map_name, min_ci):
    group = f[map_name]
    sample = group["Sample"]
    grid = _text(sample["Grid Type"][()])
    n_rows, n_cols = int(_number(sample["Number Of Rows"])), int(_number(sample["Number Of Columns"]))
    x_step, y_step = float(_number(sample["Step X"])), float(_number(sample["Step Y"]))
    records = group["EBSD/ANG/DATA/DATA"][()]
    if grid not in ("SqrGrid", "HexGrid"):
        raise ValueError(f"Unknown grid type {grid!r}.")
    if len(records) != n_rows * n_cols:
        raise ValueError(f"{len(records)} points, but the grid is {n_rows} x {n_cols} = {n_rows * n_cols}.")

    phases = {}
    for number in sorted(group["EBSD/ANG/HEADER/Phase"], key=int):
        p = group["EBSD/ANG/HEADER/Phase"][number]
        phases[int(number)] = {
            "name": _text(p["Material Name"][()]), "formula": _text(p["Formula"][()]),
            "symmetry": int(_number(p["Symmetry"])),
            "lattice_constants": [float(_number(p[f"Lattice Constant {k}"])) for k in ("A", "B", "C", "Alpha", "Beta", "Gamma")]}

    scan = pd.DataFrame(index=np.arange(len(records)))
    scan["phi1"], scan["PHI"], scan["phi2"] = matrix_to_euler(records["Orientations"].reshape(-1, 3, 3))
    rows, cols = np.divmod(np.arange(len(records)), n_cols)
    row_offset = 0.5 * x_step if grid == "HexGrid" else 0.0
    scan["x"] = cols * x_step + np.where(rows % 2 == 1, row_offset, 0.0)
    scan["y"] = rows * y_step
    scan["phase"] = oim_phase_numbers(records["Phase"], phases, map_name).astype(np.int64)
    # points without a solution have CI = -1; OIM's .ang export gives them phase -1 (none), but the
    # project file stores 0 there, which would read as "phase 1" in a single-phase map
    scan.loc[records["CI"] < 0, "phase"] = 0
    for vendor_name, name in _EDAX_EXTRAS.items():
        if vendor_name in records.dtype.names:
            scan[name] = records[vendor_name].astype(np.float64)
    if grid == "HexGrid":                       # the extra slot at the end of every shorter row: emptied
        slot = (rows % 2 == 1) & (cols == n_cols - 1)
        extras = [c for c in _EDAX_EXTRAS.values() if c in scan.columns]
        scan.loc[slot, ["phi1", "PHI", "phi2"] + extras] = np.nan
        scan.loc[slot, "CI"] = -1.0
        scan.loc[slot, "phase"] = 0
    scan["indexed"] = (scan["CI"] >= min_ci) & (scan["phase"] > 0)
    scan.attrs.update(grid=grid, x_step=x_step, y_step=y_step, nrows=n_rows, ncols_odd=n_cols,
                      ncols_even=n_cols - 1 if grid == "HexGrid" else n_cols, row_offset_um=row_offset,
                      phases=phases, min_ci=min_ci, format="EDAX APEX .edaxh5")
    return scan


def read_h5(file_path, map_name=None, min_ci=0.1):
    """Read one EBSD map from a Bruker or EDAX HDF5 file into the standard table.

    map_name: which map, from list_h5_maps (needed only when the file holds several).
    min_ci: EDAX only; points with a confidence index below this are "not indexed".
    """
    with h5py.File(file_path, "r") as f:
        vendor = _vendor(f)
    maps = list_h5_maps(file_path)
    map_name = _pick_map(file_path, maps, map_name)
    with h5py.File(file_path, "r") as f:
        scan = _read_bruker(f, map_name) if vendor == "bruker" else _read_edax(f, map_name, min_ci)
    scan.attrs.update(source_file=str(file_path), map_name=map_name)
    return scan
