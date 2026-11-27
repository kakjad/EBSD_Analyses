"""

An .ang file has two parts:
- a header: every line starts with "#" (phase, lattice parameters,
  step size, grid type, and the list of columns)
- the data: one row per map point, columns separated by spaces

.ang already follows this package's standard table (OIM conventions,
see file_readers/__init__.py), so no unit conversion is needed here.

read_ang() checks each file before trusting it:
- the grid must be square (SqrGrid)
- the number of data columns must match the header's column list
- the number of points must match the header's grid size

It stores the scan's description in data.attrs: grid type, step sizes,
grid size, phases (name, formula, symmetry, lattice constants), the
source file and the format.

KNOWN LIMITATIONS:
- Hexagonal grids (HexGrid) are refused, not converted. None of the
  current data uses them; add a conversion if that changes.
- Files without a COLUMN_NOTES block fall back to the 10 columns in
  ANG_COLUMNS. If such a file has a different number of columns, it
  is refused.
"""

import pandas as pd

ANG_COLUMNS = ["phi1", "PHI","phi2","x","y","IQ","CI", "Phase", "SEM","fit"]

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

def read_ang(file_path):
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
    # Keep the scan's description with the data, for later analysis steps
    data.attrs.update(grid)
    data.attrs["source_file"] = str(file_path)
    data.attrs["format"] = "EDAX OIM .ang"
    data.attrs["phases"] = parse_phases(header)

    return data