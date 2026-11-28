"""
Reader for Bruker Esprit .bcf files (EBSD/TKD orientation maps).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder; needs the packages numpy, pandas and rosettasciio)

    from pathlib import Path

    from ebsd_analyses.file_readers.bruker_bcf import read_bcf

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")      # folder with your .bcf files

    scan = read_bcf(DATA_DIR / "my_scan.bcf")     # one row per map point
    print(scan.head())                            # first 5 points
    print(scan.attrs["phases"])                   # materials in the scan
    good = scan[scan["indexed"]]                  # only reliably indexed points

COLUMNS
  Core (the same in every reader of this package):
    phi1, PHI, phi2   Bunge Euler angles, radians
    x, y              position in µm: x = column * x_step, y = row * y_step (both start at 0)
    phase             1 = first phase in scan.attrs["phases"], 2 = second, ...; 0 = no phase
    indexed           True where Esprit counts the point as indexed (see below)
  Bruker extras (as Bruker stores them):
    pattern_quality   Bruker's pattern quality, about 0.2-0.6; higher = sharper pattern.
                      NOT the same scale as EDAX "IQ". Esprit's "BC" is a rescaled version.
    bands             number of Kikuchi bands detected
    mad               mean angular deviation (degrees) between detected and calculated
                      bands; lower = better fit. Same meaning as EDAX "fit".

indexed = a phase was found AND bands >= min_bands AND mad <= max_mad.
min_bands and max_mad are read from the file itself and differ between files.

scan.attrs: format, source_file, n_rows, n_cols, first_row, first_col (where the scanned
region starts in the SEM image), x_step, y_step (µm), min_bands, max_mad, phases.

HOW THE FILE IS DECODED (FrameResultVersion 7; verified 2026-11-26 against Esprit's own
Map.txt and HDF5 exports: identical orientations at every indexed point)
  - A .bcf is a container. Orientations are in EBSDData/IndexingResults, 30 bytes per point.
  - Records are stored out of order; each carries its position as (row << 16) | column.
  - Angles are stored as the INVERSE rotation: Bunge = (180 - angle_3, PHI, 180 - angle_1).
  - Step size = SEMImage XCalibration / YCalibration (µm per pixel) x Auxiliarien AcquisitionStep.

OPEN QUESTIONS / LIMITATIONS
  - Only Bruker's record layout version 7 (FrameResultVersion = 7) is supported. Files with any other version are
    refused with an error, rather than read wrongly without warning.
  - Multi-phase files are untested (all data so far is single-phase).
  - x follows Esprit's convention, so positions and orientations both use Esprit's frame.
    This assumes Esprit is consistent with itself.
  - Uses rosettasciio's internal SFS_reader (rsciio.bruker._api), tested with version 0.16.0.
"""

from rsciio.bruker._api import SFS_reader  # rosettasciio 0.16.0; "_api" is internal to the library
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

def _read_internal_file(bcf, name):
    """Return the raw bytes of one internal file in the .bcf's EBSDData folder."""
    return bcf.vfs["EBSDData"][name].get_as_BytesIO_string().getvalue()

def _read_xml_value(bcf, name, tag):
    """Text between <tag> and </tag> in the XML internal file `name`."""
    root = ET.fromstring(_read_internal_file(bcf, name))
    return root.find(f".//{tag}").text

def _read_phases(bcf):
    """Phases from the .bcf's PhaseList: {number: {name, space_group, space_group_number, lattice_constants}}.

    Numbered from 1, like Esprit's own exports. Inside the .bcf's records
    the same phases are numbered from 0 (and -1 means "no phase").
    """
    root = ET.fromstring(_read_internal_file(bcf, "PhaseList"))
    entries = [e for e in root.iter("ClassInstance") if e.get("Type") == "TEBSDExtPhaseEntry"]
    phases = {}
    for number, entry in enumerate(entries, start=1):
        dims = [float(v) for v in entry.find(".//Cell/Dim").text.split(",")]
        angles = [float(v) for v in entry.find(".//Cell/Angles").text.split(",")]
        phases[number] = {
            "name": entry.get("Name"),
            "space_group": entry.find(".//SG").text,
            "space_group_number": int(entry.find(".//IT").text),
            "lattice_constants": dims + angles,
        }
    return phases

def _read_key_values(bcf, name):
    """Internal files written as 'key=value' lines (e.g. Auxiliarien) -> dictionary of text values."""
    text = _read_internal_file(bcf, name).decode("cp1252")
    values = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def _read_step_size(bcf):
    """Distance between map points in µm, as (x_step, y_step).

    = size of one SEM-image pixel (SEMImage XCalibration / YCalibration, µm per pixel)
      x AcquisitionStep (Auxiliarien: 1 = every pixel measured, 2 = every 2nd, ...)
    """
    acquisition_step = int(_read_key_values(bcf, "Auxiliarien")["AcquisitionStep"])
    x_step = float(_read_xml_value(bcf, "SEMImage", "XCalibration")) * acquisition_step
    y_step = float(_read_xml_value(bcf, "SEMImage", "YCalibration")) * acquisition_step
    return x_step, y_step


# One orientation record in EBSDData/IndexingResults (FrameResultVersion 7), 30 bytes
_RECORD_DTYPE = np.dtype([
    ("position", "<u4"),         # bytes  0-3: (row << 16) | column
    ("pattern_quality", "<f4"),  # bytes  4-7
    ("unknown", "<u2"),          # bytes  8-9: always 12, meaning unknown
    ("angle_1", "<f4"),          # bytes 10-13: inverse-rotation Euler angle, radians
    ("PHI", "<f4"),              # bytes 14-17: radians
    ("angle_3", "<f4"),          # bytes 18-21: radians
    ("phase", "<i2"),            # bytes 22-23: numbered from 0; -1 = no phase
    ("bands", "<u2"),            # bytes 24-25: number of bands found
    ("mad", "<f4"),              # bytes 26-29: mean angular deviation, degrees
])


def _read_records(bcf):
    """All orientation records, in the order they are stored (NOT map order)."""
    raw = _read_internal_file(bcf, "IndexingResults")
    if len(raw) % _RECORD_DTYPE.itemsize != 0:
        raise ValueError(f"IndexingResults is {len(raw)} bytes, not a whole number of {_RECORD_DTYPE.itemsize}-byte records.")
    return np.frombuffer(raw, dtype=_RECORD_DTYPE)

def _to_map_order(records):
    """Put the records in map order (row by row) using each record's own position.

    Returns (ordered records, n_rows, n_cols, first_row, first_col).
    first_row/first_col are non-zero when only part of the camera's field was scanned.
    """
    rows = (records["position"] >> 16).astype(np.int64)     # upper 16 bits
    cols = (records["position"] & 0xFFFF).astype(np.int64)  # lower 16 bits
    first_row, first_col = rows.min(), cols.min()
    n_rows = rows.max() - first_row + 1
    n_cols = cols.max() - first_col + 1

    # each point's slot when the map is read row by row
    flat = (rows - first_row) * n_cols + (cols - first_col)
    if len(np.unique(flat)) != len(records) or len(records) != n_rows * n_cols:
        raise ValueError("The record positions do not fill a rectangular grid exactly once.")

    ordered = np.empty_like(records)
    ordered[flat] = records
    return ordered, n_rows, n_cols, first_row, first_col

def _to_bunge(records):
    """Bunge Euler angles (phi1, PHI, phi2) in radians, from the .bcf's angles.

    The .bcf stores the INVERSE rotation. Inverting a Bunge rotation (a, PHI, b)
    gives (180 deg - b, PHI, 180 deg - a).

    """
    a = records["angle_1"].astype(np.float64)
    b = records["angle_3"].astype(np.float64)
    phi1 = np.mod(np.pi - b, 2 * np.pi)
    PHI = records["PHI"].astype(np.float64)
    phi2 = np.mod(np.pi - a, 2 * np.pi)
    return phi1, PHI, phi2

def _is_indexed(records, min_bands, max_mad):
    """True where Esprit counts the point as indexed: it has a phase,
    enough bands, and a small enough MAD. The limits come from the file
    itself (EBSDData/AuxIndexingOptions) and differ between files."""
    return (records["phase"] != -1) & (records["bands"] >= min_bands) & (records["mad"] <= max_mad)

def read_bcf(file_path):
    """
    Read the orientation map of a Bruker Esprit .bcf file.

    file_path: path to the .bcf (text or pathlib.Path)
    returns:   pandas DataFrame, one row per map point, in map order (row by row)
    """
    bcf = SFS_reader(str(file_path))

    # Check: the decoding below was verified for this record version only
    version = int(_read_xml_value(bcf, "Version", "FrameResultVersion"))
    if version != 7:
        raise ValueError(f"{file_path}: FrameResultVersion {version}; this reader is verified for version 7 only.")

    min_bands = int(_read_xml_value(bcf, "AuxIndexingOptions", "MinIndexedBandCount"))
    max_mad = float(_read_xml_value(bcf, "AuxIndexingOptions", "MaxMAD"))
    x_step, y_step = _read_step_size(bcf)

    ordered, n_rows, n_cols, first_row, first_col = _to_map_order(_read_records(bcf))
    phi1, PHI, phi2 = _to_bunge(ordered)
    rows = (ordered["position"] >> 16).astype(np.int64) - first_row
    cols = (ordered["position"] & 0xFFFF).astype(np.int64) - first_col

    data = pd.DataFrame({
        # core columns: the same in every reader
        "phi1": phi1, "PHI": PHI, "phi2": phi2,
        "x": -cols * x_step, "y": rows * y_step,   # Esprit's convention: x runs negative across columns
        "phase": ordered["phase"].astype(np.int64) + 1,   # 1 = first phase, 0 = none
        "indexed": _is_indexed(ordered, min_bands, max_mad),
        # Bruker extras: as Bruker stores them
        "pattern_quality": ordered["pattern_quality"],
        "bands": ordered["bands"],
        "mad": ordered["mad"],
    })

    data.attrs.update({
        "format": "Bruker Esprit .bcf", "source_file": str(file_path),
        "n_rows": int(n_rows), "n_cols": int(n_cols),
        "first_row": int(first_row), "first_col": int(first_col),
        "x_step": x_step, "y_step": y_step,
        "min_bands": min_bands, "max_mad": max_mad,
        "phases": _read_phases(bcf),
    })
    return data
