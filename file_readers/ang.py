"""
Reader for EDAX/TSL OIM .ang files (also the export format of NanoMegas ASTAR for PED data).

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder; needs the packages numpy and pandas)

    from pathlib import Path

    from file_readers.ang import read_ang

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")      # folder with your .ang files

    scan = read_ang(DATA_DIR / "my_scan.ang")     # one row per map point
    print(scan.head())                            # first 5 points
    print(scan.attrs["phases"])                   # materials in the scan
    good = scan[scan["indexed"]]                  # only reliably indexed points

COLUMNS
  Core (the same in every reader of this package):
    phi1, PHI, phi2   Bunge Euler angles, radians (as stored in the .ang)
    x, y              position in µm (as stored in the .ang)
    phase             1 = first phase in scan.attrs["phases"], 2 = second, ...; 0 = none.
                      (The .ang itself stores 0 = first phase, -1 = none.)
    indexed           True where CI >= min_ci (default 0.1) and a phase was found.
                      Only a label: no points are removed.
  EDAX extras (as EDAX stores them; whichever columns the file's header lists):
    IQ                image quality, arbitrary units; EDAX scale, often in the thousands.
                      NOT the same scale as Bruker "pattern_quality".
    CI                confidence index, 0 to 1; how clearly the indexing vote was won.
    SEM               detector signal, arbitrary units.
    fit               fit angle, degrees; lower = better. Same meaning as Bruker "mad".

FILE STRUCTURE
An .ang file has two parts:
- a header: every line starts with "#" (phase, lattice parameters,
  step size, grid type, and the list of columns)
- the data: one row per map point, columns separated by spaces

read_ang() checks each file before trusting it:
- the grid must be square (SqrGrid)
- the number of data columns must match the header's column list
- the number of points must match the header's grid size

scan.attrs: grid type, step sizes, grid size, phases (name, formula, symmetry,
lattice constants), min_ci, the source file and the format.

KNOWN LIMITATIONS
- Hexagonal grids (HexGrid) are refused, not converted. None of the
  current data uses them; add a conversion if that changes.
- Files without a COLUMN_NOTES block fall back to the 10 columns in
  ANG_COLUMNS. If such a file has a different number of columns, it is refused.
- Multi-phase files: data phase 0, 1, ... is assumed to mean header
  phase 1, 2, ... Checked only on single-phase files so far.
"""


import pandas as pd

ANG_COLUMNS = ["phi1", "PHI","phi2","x","y","IQ","CI", "phase", "SEM","fit"]

def read_ang_header(file_path):
    """Return the header lines of an .ang file, without the leading '#'."""
    header_lines = []
    with open(file_path) as file:
        for line in file:
            if not line.startswith("#"):
                break
            header_lines.append(line[1:].strip())
    return header_lines

def parse_grid_info(header_lines):
    """Pull the grid description (type, step sizes, size) out of the header."""
    info = {}
    for line in header_lines:
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return {
        "grid": info["GRID"],
        "x_step": float(info["XSTEP"]),
        "y_step": float(info["YSTEP"]),
        "ncols_odd": int(info["NCOLS_ODD"]),
        "ncols_even": int(info["NCOLS_EVEN"]),
        "nrows": int(info["NROWS"]),
    }

# OIM's column descriptions -> the names used in the standard table
OIM_TO_STANDARD = {
    "phi1": "phi1", "PHI": "PHI", "phi2": "phi2",
    "x": "x", "y": "y",
    "IQ": "IQ", "CI": "CI", "Phase index": "phase",
    "SEM": "SEM", "Fit": "fit",
}


def parse_column_names(header_lines):
    """Column names from the header's COLUMN_NOTES block, as standard-table names."""
    names = []
    for line in header_lines:
        if line.startswith("Column "):
            description = line.split(":", 1)[1]       # "phi1 [radians]"
            name = description.split("[")[0].strip()  # "phi1"
            names.append(OIM_TO_STANDARD.get(name, name))
    return names

def parse_phases(header_lines):
    """Phases from the header: {phase number: {name, formula, symmetry, lattice_constants}}."""
    phases = {}
    current = None
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key == "Phase" and len(parts) == 2:
            current = int(parts[1])
            phases[current] = {}
        elif current is None:
            continue
        elif key == "MaterialName":
            phases[current]["name"] = " ".join(parts[1:])
        elif key == "Formula":
            phases[current]["formula"] = " ".join(parts[1:])
        elif key == "Symmetry":
            phases[current]["symmetry"] = int(parts[1])
        elif key == "LatticeConstants":
            phases[current]["lattice_constants"] = [float(v) for v in parts[1:7]]
    return phases

def read_ang(file_path, min_ci=0.1):
    """
    Read an .ang file into the standard table.

    file_path: path to the .ang file (text or a pathlib.Path)
    returns:   pandas DataFrame, one row per map point
    """
    header = read_ang_header(file_path)
    grid = parse_grid_info(header)

    # Check 1: hexagonal grids need converting first (not supported yet)
    if grid["grid"] != "SqrGrid":
        raise ValueError(
            f"{file_path}: grid type is {grid['grid']}; "
            "only square grids (SqrGrid) are supported so far."
        )

    # Column names from the header; older .ang files have no COLUMN_NOTES block
    names = parse_column_names(header)
    if not names:
        names = ANG_COLUMNS

    data = pd.read_csv(file_path, sep=r"\s+", comment="#", header=None)

    # Check 2: every data row must have one value per column name
    if data.shape[1] != len(names):
        raise ValueError(
            f"{file_path}: the data has {data.shape[1]} columns, "
            f"but the header names {len(names)}: {names}"
        )
    data.columns = names

    # Check 3: the data must have exactly as many points as the header says
    expected_points = grid["ncols_odd"] * grid["nrows"]
    if len(data) != expected_points:
        raise ValueError(
            f"{file_path}: found {len(data)} points, but the header describes "
            f"{grid['ncols_odd']} x {grid['nrows']} = {expected_points}."
        )
    # Core columns, the same in every reader of this package
    data["phase"] = data["phase"] + 1        # EDAX: 0 = first phase, -1 = none -> 1 = first phase, 0 = none
    data["indexed"] = (data["CI"] >= min_ci) & (data["phase"] > 0)

    # Keep the scan's description with the data, for later analysis steps
    data.attrs.update(grid)
    data.attrs["source_file"] = str(file_path)
    data.attrs["format"] = "EDAX OIM .ang"
    data.attrs["phases"] = parse_phases(header)
    data.attrs["min_ci"] = min_ci

    return data